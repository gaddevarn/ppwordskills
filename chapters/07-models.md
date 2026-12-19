# В · Классификаторы и другие задачи

## Какие три модели взять сразу

**Для текущего варианта** в ноутбуке готовы LogisticRegression, RandomForest и ExtraTrees. Это быстрая линейная точка отсчёта и два ансамбля с разными способами построения деревьев. Если требуется более разнообразное сравнение, замени один лес на KNN или SVC и включи масштабирование.

| Модель | Когда стоит | Когда отложить | Первая настройка |
|---|---|---|---|
| DummyClassifier | Нужен нижний ориентир | Не считать одной из трёх содержательных | most_frequent |
| LogisticRegression | Нужны скорость, коэффициенты и вероятности | Сложные нелинейные границы | C, class_weight |
| KNeighborsClassifier | Небольшое число осей, похожие объекты | Много шума, высокая размерность | n_neighbors, weights |
| SVC с RBF | Несколько тысяч строк, кривые границы | Очень много строк, мало времени на вероятности | C, gamma |
| GaussianNB | Очень быстрый ориентир | Сильно зависимые оси, сложные распределения | var_smoothing |
| DecisionTree | Нужны простые правила | Глубокое дерево нестабильно | max_depth, min_samples_leaf |
| RandomForest | Табличные взаимодействия и шум | Мало памяти или очень быстрый отклик | max_features, min_samples_leaf |
| ExtraTrees | Быстрая дополнительная нелинейная модель | Слишком грубые разбиения на малом наборе | max_features, min_samples_leaf |
| HistGradientBoosting | Числа, NA, нелинейности | Очень маленькие классы и плохая настройка | learning_rate, max_leaf_nodes |
| LinearSVC, SGD | Много разреженных полей | Скачать вероятности нужно немедленно | C либо alpha |
| MLPClassifier | Есть время на масштаб и подбор | Времени мало, нестабильная сходимость | hidden_layer_sizes, alpha |

### Правило выбора

Сравни один основной критерий на одних и тех же фолдах. Если качество почти одинаково, учитывай разброс, размер модели, время fit, доступность predict_proba и простоту доставки. Не выбирай сложную схему только из-за лишней тысячной на одном разбиении.

## Линейные модели и дискриминантный анализ

~~~python
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
lr = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                   LogisticRegression(C=1,max_iter=1500,class_weight="balanced"))
lr.fit(Xtr,ytr)
m = lr.steps[-1][1]
print(m.classes_,m.coef_.shape)
print(pd.DataFrame(m.coef_,columns=Xtr.columns,
                   index=m.classes_ if len(m.classes_)>2 else [m.classes_[1]]))
~~~

У логистической регрессии линейные оценки превращаются в вероятности. Маленький **C** усиливает регуляризацию, большой разрешает более гибкую подгонку. При одинаковом масштабе можно сопоставлять модули коэффициентов. Для двух классов единственная строка относится к положительному классу `classes_[1]`. Для многоклассового случая полезно сравнить коэффициенты двух конкретных классов.

| Альтернатива | Сильная сторона | Быстрый старт |
|---|---|---|
| SGDClassifier | Быстро обновляет веса на больших данных | `loss="log_loss", alpha=1e-4, random_state=42` |
| LinearSVC | Линейное разделение в высокой размерности | `C=.5, class_weight="balanced"` |
| LDA | Общая ковариация и линейные границы | `solver="lsqr", shrinkage="auto"` |
| QDA | Ковариация отдельная по классу | `reg_param=.1` для стабилизации |

**ConvergenceWarning.** Проверь масштаб, бесконечности, экстремумы. Увеличь max_iter и сравни с меньшим C. У SGD направление другое, рост alpha усиливает регуляризацию. У LinearSVC есть decision_function, но нет прямого predict_proba. Для четырёх ROC можно брать отдельные столбцы оценок, а для средней многоклассовой функции с вероятностями нужна другая схема.

## Ближайшие соседи, ядра и наивный Байес

~~~python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
options = {
 "knn":(KNeighborsClassifier(),{"model__n_neighbors":[5,15,31],
                               "model__weights":["uniform","distance"]}),
 "svm":(SVC(kernel="rbf"),{"model__C":[1,5],
                            "model__gamma":["scale",.1]}),
 "nb":(GaussianNB(),{"model__var_smoothing":[1e-9,1e-7]})}
~~~

### KNN

Малое k чувствительно к шуму, большое сглаживает границу и может скрыть редкий класс. `weights="distance"` усиливает близкие точки. `p=1` — манхэттенское расстояние, `p=2` — евклидово. k должно помещаться в минимальный обучающий фолд. Обучение дешёвое, прогноз ищет соседей и хранит выборку. Стандартизируй после заполнения пропусков.

### SVC

У RBF высокая gamma означает очень локальное влияние точки. Высокое C увеличивает цену ошибок на обучении. Сочетание высоких C и gamma способно запомнить train. Начни с gamma="scale". Для ROC по одному классу используй непрерывные оценки, если доступна форма OvR. Калибровка требует дополнительного времени и корректных групповых фолдов. Для готового app.py проще выбрать вероятностную модель.

### Наивный Байес

GaussianNB работает с непрерывными числами и оценивает распределение каждого поля по классу. Зависимые оси нарушают условную независимость, поэтому уверенность может быть чрезмерной. MultinomialNB подходит неотрицательным счётчикам, например частотам слов. BernoulliNB — бинарным флагам. Не передавай отрицательные ускорения в MultinomialNB.

**Подключение к шаблону.** Для KNN и SVC замени условие выбора scaler на `name in {"LogisticRegression","knn","svm"}`. Дополни METHODS приложения и ветку оценок для моделей без вероятностей. Словарь выше описывает сетки, его создание ничего не обучает.

## Дерево решений и два леса

~~~python
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
tree = DecisionTreeClassifier(max_depth=3,min_samples_leaf=15,
                              random_state=42).fit(Z,ytr)
print(export_text(tree,feature_names=list(Z.columns),max_depth=2))
fig,ax = plt.subplots(figsize=(13,5))
plot_tree(tree,feature_names=list(Z.columns),class_names=tree.classes_,
          filled=True,rounded=True,max_depth=2,fontsize=7,ax=ax)
plt.show()
~~~

Дерево спрашивает, по какую сторону порога находится запись. Подходящий порог уменьшает неоднородность меток в дочерних узлах. В листе доли классов дают оценку вероятности. Глубокий лист с одной записью может дать 100% уверенности без надёжной проверки.

| Ручка | Что меняет | Недообучение / переобучение |
|---|---|---|
| max_depth | Максимальную длину пути | При слишком плоском увеличить, при разрыве train–CV уменьшить |
| min_samples_leaf | Минимум строк в листе | Рост сглаживает прогноз |
| min_samples_split | Минимум объектов для разделения узла | Уменьшение разрешает мелкие ветви |
| max_features | Сколько полей пробовать в узле | Меньше полей дают более разные деревья |
| n_estimators | Число деревьев | Больше обычно уменьшает разброс, повышает время и размер |
| class_weight | Относительную цену ошибки класса | Проверяй precision и recall вместе |
| ccp_alpha | Штраф за сложность дерева | Рост сильнее обрезает ветви |

**RandomForest** по умолчанию использует подвыборки с возвращением. В узле ищет хороший порог на случайном наборе кандидатов. **ExtraTrees** по умолчанию берёт всю обучающую выборку и выбирает среди случайно сгенерированных порогов. Это даёт разные ошибки деревьев. В обоих случаях итог строится по средним вероятностям.

Оценка out-of-bag делит строки, при повторных людях она не заменяет проверку по группам. Для демонстрации рисуй небольшое отдельное дерево или одно дерево ансамбля с ограничением глубины и честной подписью.

## Бустинг в sklearn и быстрые альтернативы

Бустинг последовательно корректирует ошибки текущего ансамбля. При меньшем learning_rate обычно нужно больше итераций. Меняй глубину, число листьев и скорость небольшими сетками. Лес строит деревья независимо, поэтому эти параметры у него другие.

~~~python
from sklearn.ensemble import (HistGradientBoostingClassifier,
    GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.model_selection import GridSearchCV
hist = HistGradientBoostingClassifier(max_iter=100,
           early_stopping=False,random_state=42)
h = GridSearchCV(hist,{"learning_rate":[.05,.12],
                       "max_leaf_nodes":[15,31]},cv=folds,
                 scoring="f1_macro",error_score="raise")
h.fit(Xtr,ytr)
print(h.best_params_,h.best_score_)
~~~

| Вариант | Стоит взять | Когда не брать |
|---|---|---|
| HistGradientBoosting | Плотная числовая таблица, естественные NaN | Широкая разреженная OneHot-матрица |
| GradientBoosting | Малый набор, нужны понятные этапы | Очень много строк, большие сетки |
| AdaBoost | Простые базовые правила | Много выбросов и ошибочных меток |
| VotingClassifier | Уже проверенные разные модели | Мало времени, вероятности несопоставимы |
| StackingClassifier | Есть корректные out-of-fold признаки | Повторы людей, нет времени организовать внутреннее разбиение |

Внутренняя случайная валидация early stopping может смешивать людей. При короткой сетке безопаснее отключить её и оценивать фиксированное число итераций групповыми фолдами. Финальный test никогда не передавай в eval_set для выбора числа деревьев.

**Скорость.** Начни с 60–120 итераций и двух размеров дерева, замерь время. Если лес уже выполняет требования и приложение ещё не начато, переходи к С. Нейросеть на небольшой таблице не является обязательным этапом. Если пробуешь MLPClassifier, стандартизируй и оценивай сходимость и стабильность по seed.

## CatBoost, XGBoost и Optuna

Эти расширения полезны, когда уже работают основной классификатор и приложение. Скрипты ниже самостоятельны. Они не входят в минимальные зависимости. Проверяй наличие и версию пакета на месте.

~~~python
from catboost import CatBoostClassifier
cat = CatBoostClassifier(iterations=140,depth=5,learning_rate=.1,
          loss_function="MultiClass",verbose=False,random_seed=42,
          thread_count=2,allow_writing_files=False)
# Для смешанной U перед fit отдельно заполни строки пропусков
U = df[features + ["gender","race"]].copy()
for c in ["gender","race"]:
    U[c] = U[c].astype("string").fillna("unknown").astype(str)
cat.fit(U.iloc[tr],ytr,cat_features=["gender","race"])
print(cat.predict(U.iloc[te].head(3)).ravel())
~~~

CatBoost удобен при реальных номинальных полях. Категории должны иметь согласованный строковый или целочисленный тип. Не включай ID участника из-за простоты передачи категорий. Для перебора можно передать cat_features в конструктор и выполнить GridSearchCV с depth и learning_rate.

~~~python
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
enc = LabelEncoder().fit(ytr)
xgb = XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.1,
                    tree_method="hist",n_jobs=2,random_state=42,
                    eval_metric="mlogloss")
xgb.fit(Xtr,enc.transform(ytr))
names = enc.inverse_transform(xgb.predict(Xte.head(3)).astype(int))
print(names)
~~~

У XGBoost в многоклассовой задаче согласуй коды от 0 до K−1. Сохрани также enc и декодируй predict перед выгрузкой. В каждой обучающей части проверь наличие всех классов. Для настройки попробуй max_depth 3/5 и learning_rate 0,05/0,15.

**Optuna** оправдана при большем бюджете поиска. Функция objective должна возвращать среднюю CV на фиксированных фолдах, направление maximize для F1. Задай timeout и n_trials. Не используй Xte внутри objective. Для четырёх комбинаций обычная сетка проще для объяснения.

## Когда в варианте регрессия

Если цель — величина, например длительность в секундах, нужны регрессоры. Проверь единицы и допустимые значения. Номер категории или ID, записанный числом, регрессией не становится. Для групп оставь GroupKFold, для независимых строк подойдёт KFold.

| Модель | Подходит | Ограничение / настройка |
|---|---|---|
| DummyRegressor | База для сравнения | median для MAE, mean для MSE |
| LinearRegression | Линейная связь и объяснение | Чувствительна к выбросам, зависимости полей |
| Ridge | Коррелированные признаки | Стандартизация и alpha |
| Lasso, ElasticNet | Разреженные коэффициенты | alpha и l1_ratio, признаки могут заменять друг друга |
| HuberRegressor | Крупные ошибки по y | Масштаб, epsilon, итерации |
| KNeighborsRegressor, SVR | Гладкие локальные связи | Масштаб, объём данных, k или C и epsilon |
| RandomForestRegressor, ExtraTreesRegressor | Нелинейная таблица | Плохо экстраполируют за границы train |
| HistGradientBoostingRegressor | Плотные таблицы с NaN | Число листьев и итерации |

~~~python
# Только синтетическая задача с независимыми строками
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
A,t = make_regression(n_samples=400,n_features=8,noise=12,random_state=42)
u,v,r,s = train_test_split(A,t,random_state=42)
reg = GridSearchCV(make_pipeline(StandardScaler(),Ridge()),
    {"ridge__alpha":[.1,1,10]},cv=KFold(4,shuffle=True,random_state=42),
    scoring="neg_mean_absolute_error").fit(u,r)
p = reg.predict(v)
print(-reg.best_score_,mean_absolute_error(s,p),
      np.sqrt(mean_squared_error(s,p)),r2_score(s,p))
~~~

MAE в единицах цели, RMSE сильнее реагирует на крупные ошибки. R² может быть отрицательным. MAPE нестабилен около нуля. Scorer с префиксом neg меняет знак для максимизации.

## Кластеризация и аномалии без цели

Кластеризация ищет похожие записи, но номер кластера не указывает, что это ходьба. В задании с известной activity обязательна классификация. Эта страница нужна для другого варианта или дополнительного исследования.

~~~python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
U = StandardScaler().fit_transform(Z)
for k in [2,3,4,5,6]:
    lab = KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(U)
    print(k,silhouette_score(U,lab,sample_size=min(len(U),1000),
                             random_state=42))
proj = PCA(n_components=2).fit_transform(U)
plt.scatter(proj[:,0],proj[:,1],c=lab,s=5,cmap="tab10")
plt.title("Последняя проверенная кластеризация в проекции PCA")
plt.show()
~~~

| Способ | Выбирать | Проверка |
|---|---|---|
| KMeans | Компактные группы, заранее заданное k | Несколько k, силуэт, инерция, стабильность |
| DBSCAN | Неровная форма, есть шум | eps, min_samples, доля −1, масштаб |
| AgglomerativeClustering | Нужна иерархия | linkage, память на расстояния |
| GaussianMixture | Эллиптические группы, мягкая принадлежность | BIC/AIC и тип ковариации |
| IsolationForest | Ищем аномальные записи | Сравнить классы и долю флагов |
| PyOD | Нужен дополнительный метод детекции | Сверить смысл кодов аномалий |

Силуэт применим при числе меток от 2 до n−1. Для DBSCAN отдельно отчитай долю шума и посчитай силуэт только для нешума, если осталось минимум два кластера. Внешнюю разметку при наличии можно сопоставить через ARI. Не сравнивай номера кластеров и коды активности обычной accuracy. В sklearn IsolationForest аномалия имеет код −1, в типичном PyOD — 1. Проверь конкретный интерфейс.
