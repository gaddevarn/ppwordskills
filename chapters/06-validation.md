# В · Валидация, баланс и подбор

## Выбор разбиения по задаче

**Тест должен имитировать будущее применение.** Предсказываем активность нового человека — весь человек уходит в одну часть. Прогнозируем следующий час известного устройства — проверка идёт вперёд по времени. Случайные строки допустимы только при независимых объектах.

| Данные | Внешнее разделение | Внутренняя CV |
|---|---|---|
| Независимые строки, классы | train_test_split со stratify | StratifiedKFold |
| Независимые строки, число | Случайное с фиксированным seed | KFold с shuffle |
| Один человек много раз | Фолд StratifiedGroupKFold | Снова StratifiedGroupKFold на train |
| Группы, непрерывная цель | GroupShuffleSplit | GroupKFold |
| Мало групп, проверка на каждой | Групповой тест | LeaveOneGroupOut, следить за отсутствием классов |
| Будущее по прошлому | Последний интервал | TimeSeriesSplit, при необходимости gap |
| Люди и время одновременно | Явный список новых людей и дата отсечения | Своя схема индексов с обеими проверками |

~~~python
from sklearn.model_selection import (train_test_split, KFold,
                                     StratifiedKFold, cross_val_score)
# Для ДРУГОЙ таблицы с независимыми строками
u,v,r,s = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
fold_cls = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
fold_reg = KFold(n_splits=5,shuffle=True,random_state=42)
print(pd.concat([r.value_counts(normalize=True),
                 s.value_counts(normalize=True)],axis=1))
~~~

`stratify=y` сохраняет примерно исходную пропорцию классов в частях. Если 90% объектов относятся к одному классу, они не превратятся в 50%. Для стратификации по строкам каждому классу нужно хватить объектов в обе части и места в train/test. Для CV стремись иметь хотя бы K независимых носителей каждого класса.

> Код независимого split не используй вместо группового в текущем кейсе. Даже удалённый из X идентификатор не исключает узнавание человека по телосложению и характеру движений.

## Группы без пересечения участников

~~~python
from sklearn.model_selection import StratifiedGroupKFold
outer = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
tr,te = next(outer.split(X,y,groups))
Xtr,Xte = X.iloc[tr], X.iloc[te]
ytr,yte = y.iloc[tr], y.iloc[te]
gtr,gte = groups.iloc[tr], groups.iloc[te]
assert set(gtr).isdisjoint(gte)
assert set(ytr) == set(yte) == set(y)
print(pd.crosstab(groups,y).gt(0).sum())
print(pd.concat({"train":ytr.value_counts(normalize=True),
                 "test":yte.value_counts(normalize=True)},axis=1))
~~~

[StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) стремится сохранить доли при неделимых группах. Один заранее выбранный фолд из пяти даёт ориентир 20% для теста. Число строк может отличаться. Не выбирай тест по максимальному результату модели.

| Раздел | Train | Test |
|---|---:|---:|
| Людей | 26 | 6 |
| Записей | 2 814 | 685 |
| walking | 821 · 29,18% | 179 · 26,13% |
| driving | 805 · 28,61% | 194 · 28,32% |
| non-study activity | 785 · 27,90% | 215 · 31,39% |
| descending stairs | 403 · 14,32% | 97 · 14,16% |

**Если класс исчез.** Сначала посчитай число независимых людей с этим классом. Уменьши K или задай явное разбиение по группам до обучения, контролируя только покрытие и размеры. Единственного человека с классом невозможно одновременно поместить и в train, и в честный тест по новым людям. Опиши ограничение, сообщи отсутствующий класс и не вычисляй для него ROC.

Цифры таблицы получены при конкретной версии sklearn и порядке строк. Завтра подставь собственный вывод. Seed делает повторяемой процедуру в данной среде, но не гарантирует совпадения между версиями.

## CV вручную и через sklearn

~~~python
from sklearn.model_selection import cross_validate, StratifiedGroupKFold
inside = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
folds = list(inside.split(Xtr,ytr,gtr))
for i,(a,b) in enumerate(folds):
    assert set(gtr.iloc[a]).isdisjoint(gtr.iloc[b])
    assert set(ytr.iloc[a]) == set(ytr.iloc[b]) == set(ytr)
    print(i,len(a),len(b),ytr.iloc[b].value_counts().to_dict())
~~~

Материализованный список можно переиспользовать во всех сетках. Позиции `a,b` относятся к Xtr, не к исходной df. Частая ошибка — сформировать фолды по полной X, затем передать их в поиск на укороченной таблице. Возможен выход за границы или тихая подмена строк.

~~~python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
pipe = make_pipeline(SimpleImputer(strategy="median"),
                     ExtraTreesClassifier(n_estimators=80,random_state=42))
res = cross_validate(pipe,Xtr,ytr,cv=folds,
    scoring={"f1":"f1_macro","ba":"balanced_accuracy"},
    return_train_score=True,error_score="raise")
print(pd.DataFrame(res).round(3))
print(res["test_f1"].mean(), res["test_f1"].std())
~~~

В результате `test_f1` относится к **валидационным** частям CV. Отложенный Xte всё ещё закрыт. Разрыв между train и validation может указывать на переобучение. Большой разброс по фолдам может отражать разный состав людей. Три числа — слабое основание для уверенного вывода о превосходстве на тысячные доли.

**Ещё вариант.** Передай сам объект `inside` в GridSearchCV и затем `search.fit(Xtr,ytr,groups=gtr)`. При передаче готовых пар groups повторно не нужны. Не указывай просто `cv=3`, если нужно разделить участников. Для классификатора такое сокращение не знает о людях.

## Дисбаланс классов без искажения теста

| Подход | Когда применять | Цена и проверка |
|---|---|---|
| Стратификация | Классы должны быть представлены в каждой части | Частоты остаются неравными |
| class_weight="balanced" | Редкий класс важен, модель поддерживает веса | Может вырасти число ложных срабатываний |
| sample_weight | Известна цена ошибки или нужен равный вклад людей | Проверить поддержку fit у модели |
| RandomOverSampler | Нужен быстрый баланс, мало редких данных | Повторяет строки, возможно переобучение |
| RandomUnderSampler | Огромный частый класс и мало времени | Выбрасывает информацию |
| SMOTE | Непрерывное пространство и осмысленная близость | Искусственные точки могут быть невозможными |
| SMOTENC | Непрерывные и категориальные признаки вместе | Нужно задать правильные позиции категорий |
| Порог вероятности | Известны последствия FP и FN | Выбирать на валидации, проверить калибровку |

### Сколько весит класс

Для класса c вес balanced равен n / (K × n_c). При 900 обычных и 100 редких наблюдениях веса около 0,556 и 5. Суммарный вклад каждого класса становится 500. Строки не копируются. Это влияет на обучение и не гарантирует одинаковое число прогнозов по классам.

~~~python
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(ytr)
w = compute_class_weight("balanced", classes=classes, y=ytr)
print(dict(zip(classes,w.round(3))))
counts = gtr.value_counts()
person_weight = 1 / gtr.map(counts).astype(float)
person_weight = person_weight / person_weight.mean()
~~~

Веса людей полезны, когда один участник дал в сто раз больше наблюдений и требуется равный вклад каждого. Для Pipeline с последним шагом model обычно вызывают `pipe.fit(Xtr,ytr,model__sample_weight=person_weight)` при стандартной маршрутизации параметров и поддержке весов.

> Для 500 против примерно 1 000 в примере достаточно сравнить None и balanced по F1 macro и recall спуска. Если побеждает схема без весов, это допустимый результат честного сравнения.

## Ресемплинг только внутри фолдов

В [руководстве imbalanced-learn](https://imbalanced-learn.org/stable/common_pitfalls.html) разобрана типичная утечка. Если сначала создать копии или синтетических соседей, а потом разделить строки, почти одинаковые объекты могут оказаться по разные стороны проверки. Используй Pipeline из imblearn для шагов с fit_resample.

~~~python
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
balanced_pipe = ImbPipeline([
    ("fill",SimpleImputer(strategy="median")),
    ("scale",StandardScaler()),
    ("sample",RandomOverSampler(random_state=42)),
    ("model",LogisticRegression(max_iter=1500))])
grid = {"sample":["passthrough",RandomOverSampler(random_state=42),
                  SMOTE(k_neighbors=3,random_state=42)]}
search = GridSearchCV(balanced_pipe,grid,cv=folds,scoring="f1_macro",
                      error_score="raise")
search.fit(Xtr,ytr)
print(search.best_params_,search.best_score_)
~~~

### Почему такой порядок

1. Imputer устраняет NA, чтобы расстояния можно было рассчитать.
2. Scaler приводит оси к сравнимому масштабу.
3. Только обучающая часть фолда дополняется новыми наблюдениями.
4. На validation и test выполняются преобразования и predict без ресемплинга.

Для `k_neighbors=3` нужны хотя бы четыре наблюдения каждого синтезируемого класса внутри каждого обучающего фолда. Для категориальных флагов обычный SMOTE после OneHot может создать дробные категории. Начни с копирования или весов. На акселерометрах смесь разных людей способна породить неестественный сигнал.

**Не путай цели.** Выровнять обучающие частоты по требованию можно через RandomOverSampler. Для оценки оставь настоящие доли. Не комбинируй автоматически несколько компенсаций. Сначала сравни варианты по отдельности и покажи precision/recall редкой активности.

## GridSearchCV, RandomizedSearch и бюджет

~~~python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
p = Pipeline([("fill",SimpleImputer(strategy="median")),
              ("model",RandomForestClassifier(n_estimators=100,
                        random_state=42,n_jobs=1))])
params = {"model__min_samples_leaf":[1,4],
          "model__max_features":["sqrt",.8]}
gs = GridSearchCV(p,params,cv=folds,scoring="f1_macro",
                  n_jobs=1,refit=True,error_score="raise")
gs.fit(Xtr,ytr)
cols = ["params","mean_test_score","std_test_score","mean_fit_time"]
print(pd.DataFrame(gs.cv_results_)[cols].sort_values(
    "mean_test_score",ascending=False))
best_rf = gs.best_estimator_
~~~

Четыре комбинации × три фолда + один refit = 13 обучений. В основном ноутбуке три таких поиска, всего 39 fit классификаторов. Время оценишь по небольшому пробному запуску. Уменьши число комбинаций до двух на каждую модель, если осталось мало времени. Убирать настройку у двух из трёх нельзя по этому варианту.

~~~python
from scipy.stats import randint
rs = RandomizedSearchCV(p,{"model__max_depth":randint(4,21),
       "model__min_samples_leaf":randint(1,9)},n_iter=6,
       scoring="f1_macro",cv=folds,random_state=42,error_score="raise")
# rs.fit(Xtr,ytr)  # вместо полной сетки
~~~

**Как не зависнуть.** Параллельность включай в одном месте, например n_jobs=2 у поиска и 1 у леса. При нехватке памяти оставь 1 в обоих. В `error_score="raise"` причина первого сбоя видна сразу. Имя параметра — точное имя шага, два подчёркивания и параметр. Проверь `p.get_params()`. После refit экземпляр уже обучен на всём Xtr.

## Время, группы и скрытая утечка

~~~python
from sklearn.model_selection import TimeSeriesSplit, GroupShuffleSplit
# Только для одного упорядоченного непрерывного ряда с равным шагом
seq = d.loc[d.subj_id.eq(d.subj_id.iloc[0])].sort_values("time_s")
ts = TimeSeriesSplit(n_splits=3,gap=5)
for a,b in ts.split(seq):
    print(seq.iloc[a].time_s.max(),seq.iloc[b].time_s.min())
# Групповое случайное разбиение без гарантии стратификации
gs = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
a,b = next(gs.split(X,y,groups))
assert set(groups.iloc[a]).isdisjoint(groups.iloc[b])
~~~

`gap=5` исключает пять позиций между обучением и валидацией. Это не пять секунд без равного шага. При перекрывающихся окнах разнеси исходные интервалы так, чтобы один фрагмент сигнала не повторялся в обеих частях. Если горизонты метки уходят в будущее, проверь также их правый край.

| Симптом | Возможная причина | Исправление |
|---|---|---|
| Почти идеальная оценка | В X осталась цель или производный от неё код | Проверить список полей, момент появления данных |
| При разбиении по людям метрика резко падает | Запоминание профиля участника | Оставить честный split, описать разницу |
| Высокая CV, слабый тест | Подбор по множеству вариантов, сдвиг людей | Сравнить состав групп и разброс без настройки по тесту |
| Странно хорошие результаты после fillna | Заполнение до CV, среднее по классу | Перенести обучаемые шаги в Pipeline |
| Прогнозу нужна история, которой нет в CSV | Агрегация по будущим измерениям | Пересмотреть доступные признаки |
| Повторный запуск меняет выборку | Сортировка, отсутствие seed, изменённый df | Читать вход заново и фиксировать индексы |

Запиши в отчёте один явный инвариант. «Множества участников train и test не пересекаются. То же проверено для каждой пары обучающей и валидационной части. Ни в одном тестовом фолде не менялись частоты классов вручную».
