# А · Справочник pandas и NumPy

## Чтение файлов без потери данных

Прежде чем угадывать параметры, посмотри на первые две строки обычным текстом. Если заголовок имеет 20 имён, а таблица один столбец, первым делом проверь `sep`. Для одиночного `$` годится стандартный движок. В регулярных выражениях `$` имеет специальный смысл.

~~~python
from pathlib import Path
path = Path("input/data.csv")
with path.open(encoding="utf-8-sig") as f:
    print(repr(f.readline()), repr(f.readline()[:90]))
a = pd.read_csv(path, sep="$", encoding="utf-8-sig",
                dtype={"subj_id":"string"}, na_values=["?", "нет"])
print(a.shape, a.columns.tolist())
~~~

| Параметр или вызов | Когда нужен | Что проверить |
|---|---|---|
| `sep=";"`, `decimal=","` | Европейская запись чисел | Нет ли разделителя тысяч |
| `encoding="cp1251"` | Старый русский CSV после ошибки UTF-8 | Кириллица читается, нет искажений |
| `keep_default_na=False` | Код «NA» имеет смысл | Явно перечисли настоящие пустоты |
| `header=None, names=cols` | Файл без шапки | Первая запись сохранилась |
| `skiprows=2, nrows=100` | Служебные строки или разведка | Заголовок на нужной строке |
| `usecols=cols` | Очень широкая таблица | Отдельно упорядочи через `a[cols]` |
| `chunksize=50000` | Не помещается в память | Возвращается итератор, не DataFrame |
| `pd.read_excel(p, sheet_name=0)` | XLSX, движок openpyxl | Проверить лист и объединённые ячейки |
| `pd.read_parquet(p, columns=cols)` | Есть pyarrow | Типы и восстановленный индекс |
| `pd.read_json(p, lines=True)` | JSON-объект на каждой строке | Вложенные поля раскрыть json_normalize |

У [read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) есть `on_bad_lines`. Не ставь `"skip"` для X и y без ключа. Пропущенная строка сдвинет соответствие всех следующих меток. Лучше остановиться, найти номер дефектной строки и восстановить связь.

## Паспорт таблицы за одну ячейку

~~~python
print(df.shape, df.size, df.empty)
df.info(memory_usage="deep")
print(df.head(3).T)
print(df.sample(n=min(3,len(df)), random_state=42))
audit = pd.DataFrame({
    "тип": df.dtypes.astype(str),
    "есть": df.count(), "NA": df.isna().sum(),
    "% NA": df.isna().mean().mul(100).round(2),
    "разных": df.nunique(dropna=False),
    "пример": df.iloc[0] if len(df) else None
}).sort_values("% NA", ascending=False)
print(audit.to_string())
print(df.describe(include="all").T)
~~~

| Вопрос | Выражение | Тонкость |
|---|---|---|
| Сколько уникальных людей | `df.subj_id.nunique()` | По умолчанию пропуск не считается |
| Где нет вариации | `df.nunique().le(1)` | Полностью пустые тоже попадут |
| Сколько пропусков в каждой записи | `df.isna().sum(axis=1).value_counts()` | axis=1 сворачивает столбцы |
| Какие коды встречаются | `df.race.value_counts(dropna=False)` | normalize=True вернёт доли |
| Имена задублированы | `df.columns.duplicated().any()` | Парсер мог уже добавить .1 |
| Только числа | `df.select_dtypes(include="number")` | Код 0/1 по смыслу категория |
| Сколько памяти | `df.memory_usage(deep=True).sum()/2**20` | Результат в МиБ |

### Интерпретация describe

`count` исключает NA, `std` по умолчанию выборочное стандартное отклонение. 25% и 75% ограничивают среднюю половину. Для строк `unique` — число значений, `top` — одно из самых частых, `freq` — его частота. Пустая ячейка в общей сводке типов может означать неприменимую статистику. После `df.info()` не нужен внешний print, иначе в конце увидишь None.

## Выбор строк, столбцов и изменение значений

~~~python
df["age"]                         # Series
df[["age"]]                       # DataFrame, форма (n, 1)
df.loc[:, ["age", "gender"]]      # метки осей
df.iloc[:5, -3:]                  # позиции, правая граница исключена
df.at[df.index[0], "age"]         # одно значение по метке
df.iat[0, 0]                      # одно значение по позиции
mask = (df.age.between(25, 45) & df.gender.eq("female"))
part = df.loc[mask, ["subj_id","age"]].copy()
part.loc[part.age.lt(30), "band"] = "до 30"
df.query("age >= 25 and age <= 45").head()
df.filter(regex=r"^(lw|lh|la|ra)_[xyz]$")
~~~

| Операция | Рецепт |
|---|---|
| Один из вариантов | `df.activity.isin(["driving","walking"])` |
| Исключить список | `df.loc[~df.activity.isin(skip)]` |
| Логическое ИЛИ | `df.loc[(df.age > 50) \| (df.age < 25)]` |
| Оставить значения при условии | `df.age.where(df.age.ge(0))` |
| Заменить при условии | `df.age.mask(df.age.lt(0), np.nan)` |
| Сортировка по двум ключам | `df.sort_values(["subj_id","time_s"], kind="stable")` |
| Пять максимальных | `df.nlargest(5, "la_y")`, для минимума nsmallest |
| Удаление полей | `df.drop(columns=["time_s"])` |
| Переименование | `df.rename(columns={"age":"years"})` |
| Новая последовательная нумерация | `df.reset_index(drop=True)` |

**Классическая ошибка.** Запись `df[mask]["age"] = 0` адресует временный результат. Используй `df.loc[mask, "age"] = 0`. После сортировки метка 0 может оказаться не первой. В `loc[2:5]` обе границы включены при наличии меток, в `iloc[2:5]` получишь три строки. Позиции из sklearn всегда передавай в iloc.

## Строки, числа, категории и даты

~~~python
s = pd.Series([" 1 200,50 ", "?", "ошибка", None], dtype="string")
clean = (s.str.strip().str.replace(r"[\s\u00a0]", "", regex=True)
          .str.replace(",", ".", regex=False).replace({"?": pd.NA}))
num = pd.to_numeric(clean, errors="coerce")
print(s[clean.notna() & num.isna()])  # отдельно проверить «ошибка»
t = pd.to_datetime(pd.Series(["17.12.2026", "31.02.2026"]),
                   format="%d.%m.%Y", errors="coerce")
print(t.dt.year, t.dt.month, t.dt.dayofweek, t.isna())
~~~

| Задача | Рецепт | Что может пойти не так |
|---|---|---|
| Очистить шапку | `df.columns.str.strip().str.lower()` | После присваивания проверить уникальность |
| Найти часть строки | `s.str.contains("abc", regex=False, na=False)` | Точка и скобки в regex имеют смысл |
| Извлечь число | `s.str.extract(r"(\d+)", expand=False)` | Вернётся текст, нужен to_numeric |
| Разбить на части | `s.str.split("-", n=1, expand=True)` | У некоторых строк нет второй части |
| Кодировать словарём | `s.map({"да":1,"нет":0})` | Неизвестное станет NA, replace его сохранит |
| Целое с NA | `num.round().astype("Int64")` | Округление должно быть оправдано |
| Снизить память | `s.astype("category")` | Удобно при повторах, не для уникальных ID |

**Время.** `time_s` — длительность с запуска. Для него подходит `pd.to_timedelta(df.time_s, unit="s")`. Если время хранится как Unix timestamp, задай `pd.to_datetime(s, unit="s", utc=True)` после проверки единицы. Миллисекунды потребуют `"ms"`. День недели 0 означает понедельник. При неизвестном формате «03/04» выясни порядок по описанию, двусмысленность нельзя исправить моделью.

## GroupBy, агрегации и доли

~~~python
g = df.groupby("activity", dropna=False, observed=True)
summary = g.agg(rows=("subj_id","size"), people=("subj_id","nunique"),
                center=("lw_y","median"), spread=("lw_y","std"),
                valid=("lw_y","count")).reset_index()
summary["missing"] = summary.rows - summary.valid
print(summary.sort_values("rows", ascending=False))
counts = pd.crosstab(df.subj_id, df.activity)
shares = pd.crosstab(df.subj_id, df.activity, normalize="index")
print(shares.head().round(3))
~~~

| Результат | Способ | Пример |
|---|---|---|
| Одна строка на группу | `agg` | Среднее, медиана, минимум и максимум активности |
| Столько же строк, сколько было | `transform` | Центрировать внутри участника для описания |
| Отобрать целые группы | `filter` | `g.filter(lambda v: len(v) >= 20)` |
| Частота записей | `size` | Включает строки с пустым сигналом |
| Число известных значений | `count` | Может отличаться по каждому датчику |
| Количество групп | `g.ngroups` | Сверить с ожидаемыми классами |

~~~python
part = df.sort_values(["subj_id","time_s"]).copy()
person = part.groupby("subj_id")
part["number"] = person.cumcount() + 1
part["gap"] = person.time_s.diff()
part["prev"] = person.lw_y.shift(1)
part["centered"] = part.lw_y - person.lw_y.transform("mean")
~~~

### Где возникает утечка

`transform("mean")` по всем записям человека использует будущие значения. Для одиночного входа приложения такие признаки недоступны. `groupby("activity")` подходит для описания, но из класса нельзя строить вход модели. `normalize="index"` отвечает «как распределены классы внутри человека», `"columns"` — «какова доля человека внутри класса», `"all"` делит на общий итог.

## Склейка таблиц, ключи и индексы

**Если есть ключ, проверь его кратность.** Два совпадения слева и три справа дадут шесть строк. В pandas пропущенные ключи могут совпасть друг с другом. Устрани их до объединения. В приложенных метках ключа вообще нет.

~~~python
left = pd.DataFrame({"id":[1,1,2], "x":[5,7,9]})
right = pd.DataFrame({"id":[1,2], "city":["A","B"]})
joined = left.merge(right, on="id", how="left",
                    validate="many_to_one", indicator=True)
print(joined["_merge"].value_counts())
assert len(joined) == len(left) and joined._merge.eq("both").all()
joined = joined.drop(columns="_merge")
~~~

| Действие | Когда подходит | Проверка |
|---|---|---|
| inner | Нужны только совпадения | Сколько ключей потеряно |
| left | Сохранить все измерения и добавить анкету | Нет ли left_only |
| outer | Аудит расхождений в обе стороны | Есть ли right_only |
| validate="one_to_one" | По записи на ключ с обеих сторон | Дубли вызовут ошибку |
| concat по строкам | Разные батчи одной схемы | Совпадают столбцы, единицы, типы |
| concat по столбцам | Индексы уже согласованы | Сравнить index.equals |
| join | Индекс справа является ключом | Исключить дубли индекса |

~~~python
stacked = pd.concat([left.iloc[:1], left.iloc[1:]], ignore_index=True)
aligned = pd.concat([left[["id"]], left[["x"]]], axis=1)
assert aligned.equals(left)
~~~

`Series` при присваивании выравнивается по индексам. Если один объект уже прошёл `reset_index`, второй может молча разъехаться. `to_numpy()` отключает выравнивание и годится только при доказанном совпадении порядка. Для train/test после разбиения сохраняй один общий индекс или сбрасывай его у всех объектов согласованно.

## Сводные таблицы, длинный формат и экспорт

~~~python
wide = df.pivot_table(index="subj_id", columns="activity",
                      values="la_y", aggfunc="median", observed=True)
long = df.melt(id_vars=["subj_id","activity"],
               value_vars=["la_x","la_y","la_z"],
               var_name="axis", value_name="g")
print(wide.shape, long.shape)
assert len(long) == 3 * len(df)
~~~

`pivot` требует одну строку на комбинацию ключей. При повторах используй `pivot_table` с явно выбранной агрегацией. `stack` переносит уровень колонок в индекс, `unstack` делает обратное действие. Для многомерного результата `groupby().agg` удобнее сразу именовать поля.

~~~python
s = df["age"]
bands = pd.cut(s, bins=[0,25,40,60,np.inf],
               labels=["до 25","26–40","41–60","61+"])
quart = pd.qcut(s, q=4, duplicates="drop")
print(pd.crosstab(bands, df.activity, normalize="index"))
~~~

`cut` использует заданные границы. `qcut` подбирает их по квантилям. При повторах может получиться меньше групп. Для моделирования сохрани границы по train и примени их через cut к test, расширив края до бесконечности.

### Экспорт и обратная проверка

~~~python
from io import BytesIO
buf = df[["subj_id","activity"]].to_csv(index=False).encode("utf-8-sig")
back = pd.read_csv(BytesIO(buf), dtype={"subj_id":"string"})
assert list(back) == ["subj_id","activity"] and len(back) == len(df)
# При необходимости и наличии соответствующего движка
# df.to_excel("audit.xlsx", index=False, engine="openpyxl")
# df.to_parquet("audit.parquet", index=False, engine="pyarrow")
~~~

Версия для Excel может требовать `sep=";"`. В машинной сдаче ориентируйся на контракт. Числа в CSV могут менять последнюю цифру из-за представления float. Для числовой проверки используй `np.allclose(a,b,equal_nan=True)`.

## NumPy без циклов и ловушек формы

~~~python
a = np.array([[1.,2.,np.nan], [3.,4.,5.]])
print(a.shape, a.ndim, a.dtype)
print(np.nanmean(a, axis=0))    # по столбцам
print(np.nansum(a, axis=1))     # по строкам
print(np.isfinite(a).sum())
labels = np.where(a[:,0] > 2, "high", "low")
v = a[:,0].reshape(-1,1)        # (2,1) для одного признака
print(np.column_stack([v, a[:,1]]))
~~~

| Нужно | Вызов | Деталь |
|---|---|---|
| Несколько условий | `np.select([s<0,s==0],["−","0"],default="+")` | Срабатывает первое истинное |
| Ограничить диапазон | `np.clip(x,lo,hi)` | Пороги подобрать без test |
| Случайная выборка | `np.random.default_rng(42).choice(50,5,replace=False)` | Генератор создаётся один раз |
| Индексы сортировки | `np.argsort(scores)[::-1]` | По убыванию |
| Выбрать класс | `classes[proba.argmax(axis=1)]` | Индекс столбца ещё не метка |
| Стандартное отклонение | `np.std(x,ddof=1)` | По умолчанию ddof=0 |
| Подсчитать частоты | `np.unique(x, return_counts=True)` | Возвращает пару массивов |

~~~python
x, z = np.array([3., 1.]), np.array([2., 0.])
ratio = np.divide(x, z, out=np.full_like(x, np.nan), where=z!=0)
print(ratio)
~~~

`np.where(z!=0, x/z, 0)` всё равно вычисляет деление. Для безопасного отношения используй divide с where. Вычитание массива формы (n,1) из (n,) создаёт матрицу (n,n). Перед расчётом ошибки сравни формы. `ravel()` уместен для цели из одного столбца, не для матрицы признаков.
