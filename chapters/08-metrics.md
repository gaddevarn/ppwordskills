# В · Метрики и сохранение модели

## Как читать classification_report

~~~python
from sklearn.metrics import classification_report, f1_score
pred = best.predict(Xte)
classes = best.classes_
print(classification_report(yte,pred,labels=classes,digits=3,
                            zero_division=0))
rep = classification_report(yte,pred,labels=classes,output_dict=True,
                            zero_division=0)
print(pd.DataFrame(rep).T.round(3))
~~~

Для каждого класса мысленно оставь «он» и «все остальные». TP — нашли правильно. FP — ошибочно назвали этим классом. FN — пропустили настоящий класс. TN — правильно отклонили остальные.

| Показатель | Как посчитать | На какой вопрос отвечает |
|---|---|---|
| Precision | TP / (TP + FP) | Как часто верна выданная метка |
| Recall, TPR | TP / (TP + FN) | Сколько настоящих случаев нашли |
| Specificity | TN / (TN + FP) | Сколько чужих случаев правильно отвергли |
| F1 | 2TP / (2TP + FP + FN) | Насколько одновременно хороши precision и recall |
| Support | TP + FN | Сколько истинных объектов класса |
| Accuracy | Сумма диагонали / n | Доля правильных прогнозов по всем записям |

### Пример по ходьбе

Из 179 настоящих записей walking найдено 171. Ещё 16 спусков и 38 прочих записей названы ходьбой. Получается TP=171, FN=8, FP=54. Recall равен 171/179 ≈ 0,955. Precision равен 171/225 = 0,760. F1 ≈ 0,847. Модель редко пропускает ходьбу, но часто выдаёт её вместо другой активности.

**Нулевые значения.** Если класс ни разу не предсказан, знаменатель precision нулевой. `zero_division=0` задаёт соглашение вывода. Проверь support и число предсказаний. Если класса вовсе нет в тесте, нельзя содержательно судить о его полноте. Укажи это в выводе.

**Экзаменационная фраза.** «Минимальный F1 у … вследствие низкой … . Чаще всего модель путает … и … . Для улучшения проверю … на групповой CV».

## Weighted accuracy, macro, micro и weighted

В [справочнике scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html) собраны метрики и их параметры. Формулировка weighted accuracy не задаёт конкретных весов. Если организаторы дали формулу, приоритет у неё. Иначе покажи обычную accuracy, сбалансированную и accuracy с явно указанными весами. Не подменяй её weighted F1.

~~~python
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
w = compute_sample_weight("balanced",yte)
acc = accuracy_score(yte,pred)
wa = accuracy_score(yte,pred,sample_weight=w)
ba = balanced_accuracy_score(yte,pred)
print(acc,wa,ba)
print({k:f1_score(yte,pred,average=k,zero_division=0)
       for k in ["macro","weighted","micro"]})
assert np.isclose(wa,ba)  # при полном наборе классов, как здесь
~~~

Взвешенная доля равна сумме весов верных ответов, делённой на сумму всех весов. Вес каждой тестовой строки `n/(K*n_c)` даёт каждому истинному классу одинаковый суммарный вклад. Так получается среднее recall классов — balanced accuracy. Тестовые метки участвуют только в расчёте метрики. Обучающие веса считай на обучении.

| Усреднение | Расчёт | Где полезно |
|---|---|---|
| Macro F1 | Простое среднее отдельных F1 | Все активности одинаково важны |
| Weighted F1 | Усреднение F1 с весами support | Важна частота классов, редкий может потеряться |
| Micro F1 | Сначала суммировать TP, FP, FN | Для одной метки и всех классов равен accuracy |
| Weighted recall | Среднее recall по support | В той же постановке равен accuracy |
| Binary F1 | Для явно заданного pos_label | Только двоичная задача |

**Проверка здравого смысла.** При 90 обычных и 10 редких случаях ответ «всегда обычный» даёт accuracy 0,90, recall редкого класса 0 и balanced accuracy 0,50. В нашем четырёхклассовом запуске константа даёт balanced accuracy 0,25. Macro F1 вычисляется по отдельным F1, а не как гармоническое среднее уже усреднённых precision и recall.

## Матрица ошибок и разбор провалов

![Числа и доли ошибок на контрольной выборке](../images/confusion.png)

Рисунок показывает фактический запуск ExtraTrees на 685 строках. Строки — истинные классы, столбцы — прогнозы. Правая карта нормирована по строкам. На диагонали справа виден recall каждого класса. При нормировке по столбцам на диагонали будет precision для предсказываемых классов.

~~~python
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
fig,axes = plt.subplots(1,2,figsize=(14,5))
for ax,normal in zip(axes,[None,"true"]):
    ConfusionMatrixDisplay.from_predictions(
        yte,pred,labels=best.classes_,normalize=normal,
        values_format="d" if normal is None else ".2f",
        cmap="Blues",colorbar=False,xticks_rotation=30,ax=ax)
fig.tight_layout()
plt.show()
~~~

### Найти наиболее частые пары ошибок

~~~python
err = pd.DataFrame({"fact":yte,"guess":pred,"id":gte},index=yte.index)
bad = err.loc[err.fact.ne(err.guess)]
print(bad.groupby(["fact","guess"]).size().sort_values(ascending=False))
print(err.fact.ne(err.guess).groupby(err.id).agg(["mean","size"]))
~~~

Среди 215 прочих активностей 38 ушли в walking. Это около 17,7% строки. Среди 97 спусков 16 приняты за ходьбу, около 16,5%. Все 194 случая driving обнаружены, но три прочих события тоже получили driving. Поэтому recall вождения равен 1, precision ниже 1.

**Формулировка ограничения.** «Контрольная часть включает шесть новых участников. Высокое качество по записям не гарантирует такую же точность для каждого нового человека». Не публикуй таблицу ID из диагностики в открытом репозитории.

## ROC-AUC и Precision–Recall для четырёх классов

![Кривые на контрольной выборке ExtraTrees](../images/roc.png)

~~~python
from sklearn.metrics import (roc_curve, auc, roc_auc_score,
                             precision_recall_curve, average_precision_score)
P = best.predict_proba(Xte)
fig, (a,b) = plt.subplots(1,2,figsize=(13,5))
for j,c in enumerate(best.classes_):
    truth = yte.eq(c)
    if truth.nunique() < 2:
        print("Недостаточно классов для ROC:",c)
        continue
    fpr,tpr,_ = roc_curve(truth,P[:,j])
    prec,rec,_ = precision_recall_curve(truth,P[:,j])
    ap = average_precision_score(truth,P[:,j])
    a.plot(fpr,tpr,label=f"{c}: {auc(fpr,tpr):.3f}")
    b.step(rec,prec,where="post",label=f"{c}: {ap:.3f}")
a.plot([0,1],[0,1],"k--")
a.set(xlabel="FPR",ylabel="Recall",title="ROC OvR")
b.set(xlabel="Recall",ylabel="Precision",title="PR и AP")
for ax in (a,b): ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
~~~

**OvR** превращает каждый класс в отдельную бинарную задачу. FPR — доля остальных, ошибочно принятых за нужный класс. При изменении порога меняются FPR и TPR. Пунктир — случайное ранжирование. В PR ориентир precision равен доле соответствующего класса. AP — взвешенная по приростам recall сумма precision, она может отличаться от трапециевидной площади.

Столбцы P идут в порядке `best.classes_`. Нельзя брать вместо них `predict`. Сводное значение для полного теста — `roc_auc_score(yte,P,labels=best.classes_,multi_class="ovr",average="macro")`. В примере ≈ 0,986. Высокая способность ранжировать не исключает путаницу при выборе одного из четырёх классов.

## Порог решения и калибровка

В основном задании нужна одна метка из четырёх. Используй `best.predict`. Порог 0,5 имеет естественный смысл только для некоторых двоичных задач. Четыре независимых порога могут одновременно принять два класса или отвергнуть все.

### Бинарный пример на обучении

~~~python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve
from sklearn.base import clone
target = ytr.eq("descending stairs").astype(int)
binary = clone(fitted[candidate])
pv = cross_val_predict(binary,Xtr,target,cv=folds,
                       method="predict_proba")[:,1]
pr,rc,thresholds = precision_recall_curve(target,pv)
f = 2*pr[:-1]*rc[:-1] / np.maximum(pr[:-1]+rc[:-1],1e-12)
i = f.argmax()
threshold = thresholds[i]
print("Порог по OOF",threshold,"F1 на подборе",f[i])
binary.fit(Xtr,target)
p_test = binary.predict_proba(Xte)[:,1]
decisions = (p_test >= threshold).astype(int)
~~~

Здесь 1 однозначно означает спуск. Последние precision и recall не имеют соответствующего порога, потому срез [:-1]. OOF означает прогноз для строки от модели, обученной без её фолда. F1, по которому выбирали порог, оптимистичен. На контрольных строках оцени решение один раз, не корректируя порог.

### Как понять вероятность 0,8

Если среди похожих случаев с оценкой около 0,8 событие встречается примерно в 80%, оценка согласуется с частотой. Проверить можно на отложенных данных. ROC-AUC проверяет порядок, калибровочная кривая — соответствие частот.

~~~python
from sklearn.calibration import calibration_curve
obs,score = calibration_curve(target,pv,n_bins=8,strategy="quantile")
plt.plot(score,obs,"o-")
plt.plot([0,1],[0,1],"k--")
plt.xlabel("Средний прогноз")
plt.ylabel("Фактическая доля")
plt.show()
~~~

Даже если интерфейс показывает максимум вероятности, подпиши его «оценка модели». Уверенность в одной строке не равна измеренной на всей выборке точности.

## Сравнение моделей и решение по заданию

Контрольный прогон выполнен на 12 осях, с медианой внутри Pipeline, тремя фолдами на обучении и четырьмя комбинациями на модель. Числа ниже служат примером проверки вычислений. Не копируй их, если изменились файл, признаки, seed или версия sklearn.

| Модель | CV F1 macro ± SD | Test F1 macro | Accuracy | Balanced | F1 weighted |
|---|---:|---:|---:|---:|---:|
| Dummy | — | 0,104 | 0,261 | 0,250 | 0,108 |
| LogisticRegression | 0,681 ± 0,008 | 0,699 | 0,728 | 0,706 | 0,734 |
| RandomForest | 0,880 ± 0,010 | 0,893 | 0,895 | 0,891 | 0,895 |
| ExtraTrees | 0,894 ± 0,011 | 0,895 | 0,898 | 0,890 | 0,898 |

### Почему победил ExtraTrees

Целевой критерий заранее выбран как F1 macro, чтобы спуск получил одинаковый вклад с прочими классами. На этих данных лидер CV и лидер контрольной таблицы совпали. В лучшей конфигурации ExtraTrees использованы 120 деревьев, `max_features="sqrt"` и `class_weight=None`. У RandomForest чуть выше balanced accuracy. Разница F1 на тесте около 0,0027. При шести отложенных участниках это слабое основание для заявления об универсальном превосходстве.

### Если два лидера расходятся

В обычной работе заранее выбери модель и параметры по CV. Затем оцени её на нетронутом тесте. В данном пункте 2.5 просят сравнить алгоритмы на отложенных данных и выбрать лучший. Покажи, кто лидировал до открытия теста, затем итоговую таблицу и решение по сформулированному правилу. Если тест повлиял на выбор, назови его выборкой сравнения. Для новой независимой оценки потребовались бы другие люди.

**Проверка воспроизводимости.** Запиши версии Python, pandas и sklearn, размер теста, порядок классов и seed. Параметры бери из `best_params_`, а значения метрик из таблицы до округления. Не сортируй заранее округлённые результаты.

## Сохранение модели без сюрпризов

~~~python
from pathlib import Path
import joblib, sklearn
out = Path("result/B")
out.mkdir(parents=True,exist_ok=True)
bundle = {"pipe":best, "features":list(Xtr.columns),
          "classes":list(best.classes_), "name":winner,
          "sklearn":sklearn.__version__,
          "cv":float(cv_table.loc[winner,"cv"]),
          "n_train":len(Xtr), "n_people":gtr.nunique()}
joblib.dump(bundle,out/"best.joblib",compress=3)
loaded = joblib.load(out/"best.joblib")
v = Xte.loc[:,loaded["features"]]
np.testing.assert_array_equal(best.predict(Xte),
                              loaded["pipe"].predict(v))
np.testing.assert_allclose(best.predict_proba(Xte),
                           loaded["pipe"].predict_proba(v))
~~~

### Что должно пережить перезапуск

- Imputer с обученными значениями, scaler, кодировщик и классификатор. Для этого сохраняй весь обученный Pipeline.
- Порядок и имена входов, декодер при числовых метках, правило порога при его изменении, версии библиотек.
- Импортируемые функции из отдельных файлов, если они были частью преобразования. В стандартном шаблоне такие функции не нужны.
- Для страницы «О проекте» название метода, число обучающих записей и фактическая метрика CV.

**Защита от рассогласования.** `best.joblib` в шаблоне — словарь, а `ExtraTrees.joblib` — сам Pipeline. Если увидел ошибку «dict has no attribute predict», обратись к ключу pipe. Обратная ошибка возникает при подстановке голого Pipeline вместо словаря.

**Безопасность.** joblib использует механизмы pickle. Открывай только собственные доверенные модели. Не добавляй загрузчик произвольного joblib от посетителя. Сохраняй и читай модель в совместимой среде. Повторный запуск с новой версией sklearn надёжнее организовать через повторное обучение из исходного кода.
