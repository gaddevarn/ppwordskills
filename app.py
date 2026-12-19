"""Запуск из терминала: python -m streamlit run app.py"""
from pathlib import Path
from io import BytesIO, StringIO
import csv
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "best.joblib", HERE / "result" / "B" / "best.joblib"]
MODEL = next((p for p in SOURCES if p.is_file()), SOURCES[-1])
METHODS = {
    "LogisticRegression": "После стандартизации осей линейная модель считает "
        "оценки классов и переводит их в вероятности.",
    "RandomForest": "Деревья учатся на случайных подвыборках с возвращением. "
        "В узлах выбираются разбиения по части осей. Лес усредняет вероятности деревьев.",
    "ExtraTrees": "В узлах деревьев сравниваются случайные пороги по подмножеству "
        "осей. Усреднение вероятностей деревьев снижает разброс отдельных прогнозов."
}

@st.cache_resource
def load_model(path, stamp):
    # stamp меняется при перезаписи файла. Загружай только свою локальную модель.
    return joblib.load(path)

def parse_csv(blob, features):
    if not blob or len(blob) > 10 * 1024**2:
        raise ValueError("Нужен непустой CSV до 10 МБ.")
    text = blob.decode("utf-8-sig")
    header = text.splitlines()[0] if text.strip() else ""
    sep = max([",", ";", "$", "\t"], key=header.count)
    reader = csv.reader(StringIO(text), delimiter=sep, strict=True)
    names = [s.strip() for s in next(reader, [])]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError("Проверьте пустые или повторяющиеся заголовки.")
    for row in reader:
        if row and len(row) != len(names):
            raise ValueError(f"Строка {reader.line_num}: число полей отличается от заголовка.")
    missing = [c for c in ["subj_id", *features] if c not in names]
    if missing:
        raise ValueError("Нет полей: " + ", ".join(missing))
    frame = pd.read_csv(BytesIO(blob), encoding="utf-8-sig", sep=sep,
                        names=names, header=0, dtype="string", keep_default_na=False)
    if frame.empty:
        raise ValueError("После заголовка нет записей.")
    ids = frame["subj_id"].str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError("Пустой subj_id. Заполните идентификаторы.")
    if ids.str.startswith(("=", "+", "-", "@")).any():
        raise ValueError("Используйте идентификаторы без префиксов формул.")
    X = pd.DataFrame(index=frame.index)
    for col in features:
        s = frame[col].str.strip().replace(["", "?", "NA", "NaN", "nan", "null"], pd.NA)
        x = pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")
        if (s.notna() & x.isna()).any() or np.isinf(x.dropna().astype(float)).any():
            raise ValueError(f"Поле {col}: ожидается конечное число или пустая ячейка.")
        X[col] = x.astype(float)
    if X.isna().all(axis=1).any():
        raise ValueError("Есть запись без единого измерения.")
    return ids, X

def predict_table(bundle, ids, X, by_id=False):
    model = bundle["pipe"]
    if by_id:
        proba = pd.DataFrame(model.predict_proba(X), columns=model.classes_)
        avg = proba.groupby(ids.to_numpy(), sort=False).mean()
        return avg.idxmax(axis=1).rename("predict").rename_axis("subj_id").reset_index()
    return pd.DataFrame({"subj_id":ids.to_numpy(), "predict":model.predict(X)})

def export_csv(table):
    return table[["subj_id", "predict"]].to_csv(index=False).encode("utf-8-sig")

def main():
    st.set_page_config(page_title="Профиль активности", page_icon="📈", layout="wide")
    page = st.sidebar.radio("Раздел", ["О проекте", "Прогноз"])
    st.sidebar.caption("4 датчика · 12 осей · ускорение в g")
    st.title("Профиль активности")
    if not MODEL.is_file():
        st.error("Нет best.joblib. Обучите модель и поместите файл рядом с app.py "
                 "или в result/B. Проверьте рабочую папку.")
        st.stop()
    try:
        bundle = load_model(str(MODEL), MODEL.stat().st_mtime_ns)
        features = bundle["features"]
        method = METHODS[bundle["name"]]
    except Exception as exc:
        st.error(f"Модель не открылась. Проверьте формат и версии библиотек. {exc}")
        st.stop()
    if bundle["sklearn"] != sklearn.__version__:
        st.warning("Версия scikit-learn отличается от обучающей. Используйте ту же среду.")
    if page == "О проекте":
        st.subheader("Как распознать движение по ускорению")
        st.write("Датчики на левом запястье, левом бедре и обеих лодыжках "
                 "измеряют ускорение по X, Y, Z. Одна строка соответствует одной записи.")
        a, b, c = st.columns(3)
        a.metric("Записей в обучении", bundle["n_train"])
        b.metric("Участников в обучении", bundle["n_people"])
        c.metric("F1 macro · среднее CV", f"{bundle['cv']:.3f}")
        st.subheader(bundle["name"])
        st.write("Пропуски заменяются медианами обучения. " + method)
        st.write("Выбирается класс с максимальной вероятностью. Участники "
                 "обучения и проверки разделены. Подъём по лестнице исключён.")
        st.write("Классы модели", " · ".join(bundle["classes"]))
        st.info("Откройте «Прогноз» в боковом меню. Подготовьте CSV с subj_id и 12 осями.")
        return
    st.subheader("Загрузка измерений")
    st.caption("CSV в UTF-8 до 10 МБ. Разделители — запятая, точка с запятой, $ или табуляция.")
    with st.expander("Обязательные столбцы и шаблон"):
        st.code(", ".join(["subj_id", *features]))
        header = pd.DataFrame(columns=["subj_id", *features]).to_csv(index=False)
        st.download_button("Скачать заголовок", header, "template.csv", "text/csv")
    file = st.file_uploader("Выберите CSV", type=["csv"])
    if file is None:
        st.info("Загрузите файл, чтобы увидеть результат.")
        st.stop()
    try:
        ids, X = parse_csv(file.getvalue(), features)
    except (ValueError, UnicodeError, csv.Error) as exc:
        st.error(f"Проверьте CSV. {exc}")
        st.stop()
    st.write(f"Записей {len(X)} · участников {ids.nunique()} · пропусков {int(X.isna().sum().sum())}")
    st.dataframe(pd.concat([ids, X], axis=1).head(5))
    by_id = False
    if ids.duplicated().any():
        st.warning("ID повторяются. У одного человека возможны разные активности.")
        by_id = st.checkbox("Один итог на ID по средним вероятностям")
        if by_id:
            st.caption("Одна метка на человека скрывает смену движений. При равенстве "
                       "выбран первый из максимальных классов в порядке модели.")
    try:
        out = predict_table(bundle, ids, X, by_id)
    except (ValueError, TypeError) as exc:
        st.error(f"Проверьте признаки и модель. {exc}")
        st.stop()
    st.subheader("Заключение")
    st.dataframe(out.head(20))
    st.download_button("Скачать заключение", data=export_csv(out),
                       file_name="predict.csv", mime="text/csv")
    st.bar_chart(out["predict"].value_counts())

if __name__ == "__main__":
    main()
