# %% [markdown]
# # Профиль активности · рабочий отчёт
# **Место № … · автор …**. Сохрани копию как `Report_НОМЕР.ipynb`.
# Входные файлы положи в `input`. Запускай по порядку из корня проекта.
# Прочти формулировку своего варианта. Замени подсказки собственными выводами.
# Этот пример для четырёх классов после исключения подъёма. Прогноз на одну запись.
# %%
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, f1_score, ConfusionMatrixDisplay, roc_curve,
    roc_auc_score, auc)
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path("input")
OUT = Path("result")
A, B, C = [OUT / k for k in ("A", "B", "C")]
for folder in (A, B, C):
    folder.mkdir(parents=True, exist_ok=True)
SEED = 42
PREPARED = False  # True — резерв из В. Тогда не выдавай А за свою очистку.
print(sys.version, pd.__version__, sklearn.__version__)
sns.set_theme(style="whitegrid", palette="colorblind")

def pack(path, files):
    assert all(f.is_file() for f in files), files
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    with ZipFile(path) as z:
        assert z.testzip() is None
        print(path, z.namelist())

# %% [markdown]
# ## А · 1.1–1.2. Загрузка и единица наблюдения
# Строка описывает измерение участника. У меток нет ключа, поэтому предполагаю,
# что исходный порядок согласован. Проверка длины необходима, но сама по себе
# не доказывает соответствие. До соединения ничего не сортирую и не удаляю.
# %%
source = ROOT / ("data_prep.csv" if PREPARED else "data.csv")
raw = pd.read_csv(source, sep="," if PREPARED else "$", dtype={"subj_id": "string"})
labels = pd.read_csv(ROOT / "labels.csv")
assert len(raw) == len(labels) and list(labels) == ["activity"]
assert "activity" not in raw and raw.columns.is_unique
df = raw.assign(activity=labels.activity.str.strip().str.lower().to_numpy())
print(df.shape, df.subj_id.nunique())
print(df.activity.value_counts(dropna=False))
print(df.isna().sum(), "Пустых ячеек:", df.isna().sum().sum())
print("Полных повторов:", df.duplicated().sum())
print(df.head(3).T)
# %% [markdown]
# ### 1.3–1.4. Состав задачи и независимая проверка
# До split фиксирую множество классов и исключаю только подтверждённые копии
# одной записи. Нельзя удалять все повторы человека. Параметры заполнения
# оцениваю позже на обучающих данных. Обоснуй каждое исключение в отчёте.
# %%
assert df.activity.notna().all() and df.subj_id.notna().all()
print(df[df.duplicated(["subj_id", "time_s"], keep=False)].T)
df = df.loc[df.activity.ne("ascending stairs")].drop_duplicates().reset_index(drop=True)
assert set(df.activity) == {"walking", "descending stairs", "driving", "non-study activity"}
assert not df.duplicated(["subj_id", "time_s"]).any(), "Проверь спорные повторы"
locations = {"lw": "левое запястье", "lh": "левое бедро",
             "la": "левая лодыжка", "ra": "правая лодыжка"}
features = [f"{s}_{k}" for s in locations for k in "xyz"]
df[features] = df[features].replace([np.inf, -np.inf], np.nan)
X, y, groups = df[features], df.activity, df.subj_id
assert not X.isna().all(axis=1).any(), "Исследуй строки без сигналов"
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr, te = next(outer.split(X, y, groups))
Xtr, Xte = X.iloc[tr], X.iloc[te]
ytr, yte = y.iloc[tr], y.iloc[te]
gtr, gte = groups.iloc[tr], groups.iloc[te]
assert set(gtr).isdisjoint(gte) and set(ytr) == set(yte) == set(y)
print("Участники:", gtr.nunique(), gte.nunique())
for name, part in [("train", ytr), ("test", yte)]:
    print(name, len(part), pd.concat([part.value_counts(),
          part.value_counts(normalize=True).rename("доля")], axis=1))
# %% [markdown]
# ### 1.4. Аудит и решение по признакам
# В модель идут 12 осей. ID нужен для группировки, время может кодировать
# порядок эксперимента. Анкетные сведения оставляю для описания выборки.
# Для итогового CSV А использую медианы train. В В заново начинаю с Xtr
# до заполнения, чтобы на каждом фолде медианы оценивались независимо.
# %%
q1, q3 = Xtr.quantile(.25), Xtr.quantile(.75)
step = 1.5 * (q3 - q1)
flags = Xtr.lt(q1 - step) | Xtr.gt(q3 + step)
audit = pd.DataFrame({"NA": Xtr.isna().sum(), "за IQR": flags.sum(),
                      "min": Xtr.min(), "max": Xtr.max()})
print(audit)
for col in ["gender", "race", "right_handed"]:
    print(df.iloc[tr][col].value_counts(dropna=False))
print(df.iloc[tr][["age", "height_in", "weight_lbs"]].describe())
print("Уникальных значений на человека, максимум:")
print(df.iloc[tr].groupby("subj_id")[["age","height_in","weight_lbs",
                                      "race","gender","right_handed"]].nunique().max())
# Пики движения могут быть полезны. IQR — сигнал к проверке, без обрезки.
med = Xtr.median()
assert med.notna().all()
def table(idx):
    t = df.iloc[idx][["subj_id", *features, "activity"]].copy()
    t[features] = t[features].fillna(med)
    assert not t.isna().any().any()
    return t
train_a, test_a = table(tr), table(te)
train_a.to_csv(A / "train.csv", index=False)
test_a.to_csv(A / "test.csv", index=False)
# %% [markdown]
# ### 1.5–1.6. Словарь, статистики и архив
# Укажи число строк до и после каждого шага и причину изменения.
# Опиши назначение каждого CSV. Ноутбук сохрани отдельно от архива.
# %%
names = {f"{s}_{k}": f"{pos}, ось {k.upper()}, ускорение в g"
         for s, pos in locations.items() for k in "xyz"}
names.update({"time_s":"секунды от запуска", "subj_id":"код участника",
    "gender":"пол", "age":"возраст, годы", "height_in":"рост, дюймы",
    "weight_lbs":"масса, фунты", "race":"категория по анкете",
    "right_handed":"1 — правша, 0 — иначе", "activity":"класс активности"})
schema = pd.DataFrame({"поле":df.columns, "тип":df.dtypes.astype(str).values,
    "описание":[names[c] for c in df],
    "роль":["вход" if c in features else "цель" if c == "activity" else
            "группа" if c == "subj_id" else "исключён" for c in df]})
print(schema.to_string(index=False))
stats = pd.concat([train_a, test_a]).describe(include="all").T
print(stats.to_string())
schema.to_csv(A / "schema.csv", index=False)
stats.to_csv(A / "stats.csv", index_label="field")
if not PREPARED:
    pack(A / "data.zip", [A / n for n in
         ["train.csv","test.csv","schema.csv","stats.csv"]])
# %% [markdown]
# ## В · 2.1–2.2. Связи между осями
# Pearson ищет линейную связь, Spearman сравнивает ранги, Kendall оценивает
# согласованность пар. Все три могут пропустить симметричную U-образную связь.
# Добавляю нелинейный метод — взаимную информацию. Сравни сильнейшие пары,
# направление и форму облака. Повторные записи человека зависимы.
# %%
from sklearn.feature_selection import mutual_info_regression
Z = Xtr.fillna(med)
pairs = {}
for method in ("pearson", "spearman", "kendall"):
    pairs[method] = Z.corr(method=method)
mi_x = pd.DataFrame({c: mutual_info_regression(Z, Z[c], random_state=SEED)
                     for c in Z}, index=Z.columns)
pairs["MI"] = (mi_x + mi_x.T) / 2
fig, axs = plt.subplots(2, 2, figsize=(13, 11))
mask = np.triu(np.ones((len(features), len(features)), dtype=bool))
for ax, (method, mat) in zip(axs.flat, pairs.items()):
    vals = mat.mask(mask).stack()
    pair = vals.abs().idxmax()
    print(method, pair, round(vals.loc[pair], 4))
    bounds = dict(vmin=-1, vmax=1, cmap="vlag") if method != "MI" else dict(vmin=0,cmap="viridis")
    sns.heatmap(mat, mask=mask, ax=ax, **bounds)
    ax.set_title(method)
fig.tight_layout()
plt.show()
# %% [markdown]
# ### 2.3. Связи с классом
# ANOVA сравнивает межгрупповую и внутригрупповую вариацию. MI улавливает
# различия формы распределений. F и MI в разных единицах. Ранги — подсказка,
# все 12 осей заранее включены в модель. Сравни медианы и перекрытие классов.
# %%
ranking = pd.DataFrame({"F": f_classif(Z, ytr)[0],
    "MI": mutual_info_classif(Z, ytr, random_state=SEED)}, index=Z.columns)
ranking["rank"] = ranking.rank(ascending=False).mean(axis=1)
ranking = ranking.sort_values("rank")
print(ranking)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col in zip(axes, ["F", "MI"]):
    ranking[col].sort_values().plot.barh(ax=ax, title=col)
fig.tight_layout()
plt.show()
top = ranking.index[0]
print(Z.groupby(ytr)[top].describe())
sns.boxplot(x=ytr, y=Z[top])
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
# %% [markdown]
# ### 2.4. Настройка каждой модели
# Линейная граница после стандартизации, лес со случайными подвыборками и
# ансамбль со случайными порогами. Фиксирую F1 macro до просмотра теста.
# Фолды материализованы один раз, поэтому все модели видят одинаковые разбиения.
# Сравни средние со стандартным отклонением и с константным ориентиром.
# %%
inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
folds = list(inner.split(Xtr, ytr, groups=gtr))
for i, (a, b) in enumerate(folds):
    assert set(gtr.iloc[a]).isdisjoint(gtr.iloc[b])
    assert set(ytr.iloc[a]) == set(ytr.iloc[b]) == set(ytr)
    print(i, ytr.iloc[b].value_counts(normalize=True).round(3).to_dict())
configs = {
    "LogisticRegression": (LogisticRegression(max_iter=1500),
        {"model__C":[0.3, 3.0], "model__class_weight":[None, "balanced"]}),
    "RandomForest": (RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=1),
        {"model__min_samples_leaf":[1, 4], "model__class_weight":[None, "balanced"]}),
    "ExtraTrees": (ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=1),
        {"model__max_features":["sqrt", .8], "model__class_weight":[None, "balanced"]})
}
fitted, rows = {}, []
for name, (model, grid) in configs.items():
    pipe = Pipeline([("fill", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler() if name == "LogisticRegression" else "passthrough"),
                     ("model", model)])
    search = GridSearchCV(pipe, grid, cv=folds, scoring="f1_macro",
                          refit=True, n_jobs=1, error_score="raise")
    search.fit(Xtr, ytr)
    fitted[name] = search.best_estimator_
    rows.append({"model":name, "cv":search.best_score_,
        "sd":search.cv_results_["std_test_score"][search.best_index_],
        "params":str(search.best_params_)})
    print(rows[-1])
cv_table = pd.DataFrame(rows).set_index("model").sort_values("cv", ascending=False)
candidate = cv_table.index[0]
print(cv_table.to_string(), "Лидер CV:", candidate)
# %% [markdown]
# ### 2.5. Единая контрольная оценка
# Вариант В просит сравнить все алгоритмы на отложенной части и выбрать лучший.
# Ниже явно показаны оба лидера. Если выбираешь по тесту, он участвует в выборе
# и уже не даёт независимую оценку победителя. Не подкручивай сетку после теста.
# %%
def scores(est):
    p = est.predict(Xte)
    return {"accuracy":accuracy_score(yte,p),
            "balanced":balanced_accuracy_score(yte,p),
            "weighted_acc":accuracy_score(yte,p,sample_weight=compute_sample_weight("balanced",yte)),
            "F1_macro":f1_score(yte,p,average="macro",zero_division=0),
            "F1_weighted":f1_score(yte,p,average="weighted",zero_division=0)}
baseline = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
print("Константа:", scores(baseline))
test_table = pd.DataFrame({n:scores(m) for n,m in fitted.items()}).T
comparison = cv_table.join(test_table).sort_values(["F1_macro","cv"], ascending=False)
print(comparison.to_string())
winner = comparison.index[0]  # для строгого выбора по CV используй candidate
best = fitted[winner]
pred = best.predict(Xte)
proba = best.predict_proba(Xte)
classes = best.classes_
print("Выбор по условию В:", winner, "Лидер CV:", candidate)
print(classification_report(yte,pred,labels=classes,digits=3,zero_division=0))
fig, (ax, roc) = plt.subplots(1,2,figsize=(14,5))
ConfusionMatrixDisplay.from_predictions(yte, pred, labels=classes,
    xticks_rotation=25, colorbar=False, cmap="Blues", ax=ax)
for j, label in enumerate(classes):
    truth = yte.eq(label)
    fpr, tpr, _ = roc_curve(truth, proba[:,j])
    roc.plot(fpr,tpr,label=f"{label} · {auc(fpr,tpr):.3f}")
roc.plot([0,1],[0,1],"k--")
roc.set(xlabel="FPR",ylabel="TPR",title="Один класс против всех")
roc.legend()
fig.tight_layout()
plt.show()
print("ROC-AUC macro OvR:", roc_auc_score(yte,proba,labels=classes,
      average="macro",multi_class="ovr"))
# %% [markdown]
# ### 2.6–2.7. Сериализация и проверка
# В архиве три настроенных Pipeline, словарь лучшей модели для приложения,
# таблица качества, два CSV и ранги. Не загружай чужие файлы joblib.
# %%
bundle = {"pipe":best, "features":features, "name":winner,
          "classes":list(classes), "sklearn":sklearn.__version__,
          "n_train":len(Xtr), "n_people":gtr.nunique(),
          "cv":float(cv_table.loc[winner,"cv"])}
joblib.dump(bundle, B / "best.joblib", compress=3)
again = joblib.load(B / "best.joblib")
np.testing.assert_array_equal(pred, again["pipe"].predict(Xte))
model_files = []
for name, model in fitted.items():
    file = B / f"{name}.joblib"
    joblib.dump(model, file, compress=3)
    model_files.append(file)
comparison.to_csv(B / "scores.csv")
ranking.to_csv(B / "ranks.csv", index_label="feature")
pack(B / "data.zip", [A/"train.csv", A/"test.csv", B/"scores.csv",
                      B/"ranks.csv", B/"best.joblib", *model_files])
# %% [markdown]
# ## С · 3.1–3.3. Проверка и сдача
# В отдельном терминале запусти `python -m streamlit run app.py`.
# Загрузи созданный ниже файл, проверь CSV. Вставь четыре своих скриншота
# в презентацию `slides.pptx` в корне проекта. Повтори последнюю ячейку.
# Укажи версии, порядок запуска, фактическое качество, ограничения и выводы.
# %%
demo = df.iloc[te][["subj_id", *features]].drop_duplicates("subj_id").head(5)
demo.to_csv(C / "example.csv", index=False)
print("Проверка загрузки:", C / "example.csv")
if Path("slides.pptx").is_file() and Path("app.py").is_file():
    pack(C / "data.zip", [Path("app.py"), Path("slides.pptx"),
         B / "best.joblib", C / "example.csv", Path("requirements.txt")])
else:
    print("Архив С ещё не собран. Нужны app.py, requirements.txt и slides.pptx.")
