# В · Атлас графиков

## Как за минуту выбрать график

**Сначала сформулируй вопрос.** В этом разделе картинки построены на синтетических числах скриптом `gallery.py`. Они показывают форму визуализации. Для выводов выполни код на учебной таблице `d` из первой главы. Категории на рисунках переведены для компактности.

| Что хочется увидеть | Первый выбор | Если первый не подошёл |
|---|---|---|
| Частоты классов | countplot, barh | Доли или crosstab при разных размерах |
| Форма числа | histplot, KDE | ECDF для сравнения без бинов |
| Хвосты, типичный диапазон | boxplot | boxenplot для больших выборок |
| Число по классам | violinplot, boxplot | stripplot, swarmplot на малой выборке |
| Два числа | scatterplot | hexbin, hist2d, двумерный KDE |
| Третья переменная | hue, style или size | Отдельные панели FacetGrid |
| Две категории | Тепловая карта долей | Нормированные составные столбцы |
| Матрица связей | heatmap | clustermap для перестановки похожих полей |
| Изменение по времени | lineplot, rolling | Панели по датчикам и участникам |
| Качество модели | Матрица ошибок и ROC | PR для редкого класса, калибровка |
| Отдельное предсказание | Локальные вклады SHAP | Сравнить с типичной строкой класса |

~~~python
fig, ax = plt.subplots(figsize=(8, 3.8))
sns.histplot(data=d, x="lw_y", bins=30, ax=ax)
ax.set(title="Левое запястье · обучающая часть",
       xlabel="Ускорение по оси Y, g", ylabel="Количество записей")
fig.tight_layout()
fig.savefig("lw_y.png", dpi=170, bbox_inches="tight")
plt.show()
~~~

Один рисунок — один проверяемый тезис. В подписи укажи выборку, единицы и размер подвыборки. Сохраняй **до** show, особенно в скрипте. Если создаёшь много рисунков в цикле, после вывода вызывай `plt.close(fig)`. Для Streamlit передавай объект `st.pyplot(fig)`.

## Гистограмма, KDE и ECDF

![Гистограмма и накопленная доля](../images/dist.png)

~~~python
fig, (a,b) = plt.subplots(1,2,figsize=(12,4))
sns.histplot(data=d, x="lw_y", hue="activity", bins=28,
             stat="density", common_norm=False, element="step",
             fill=False, ax=a)
sns.ecdfplot(data=d, x="lw_y", hue="activity", ax=b)
fig.tight_layout()
plt.show()
~~~

### Что выбирать

- **Гистограмма.** По X интервалы, по Y число или плотность. Попробуй 15 и 35 интервалов. Если второй пик появляется только при одном разбиении, не спеши объявлять две группы.
- **KDE.** `sns.kdeplot(data=d,x="lw_y",hue="activity",common_norm=False,cut=0,bw_adjust=.8)`. Слишком малая ширина окна превращает шум в пики. Для дискретных кодов или двух значений лучше столбцы.
- **ECDF.** В точке x читается доля наблюдений со значением ≤ x. Кривая выше при одном пороге — больше небольших значений. Уровень 0,5 даёт медиану. Пересечение кривых не позволяет объявить одну группу большей на всём диапазоне.

~~~python
print(d.groupby("activity").lw_y.quantile([.1,.5,.9]).unstack())
print(d.lw_y.le(0).groupby(d.activity).mean())
~~~

**Вывод по своим цифрам.** «В группе … доля lw_y ≤ 0 равна …, в группе … равна …. Распределения перекрываются в интервале …, поэтому одного порога недостаточно». При `stat="density"` площадь нормируется, высота отдельного столбца может превышать единицу.

## Boxplot, violin и boxenplot

![Два способа показать распределение](../images/box.png)

~~~python
fig, ax = plt.subplots(1,2,figsize=(13,4))
sns.boxplot(data=d, y="activity", x="lw_y", order=order,
            whis=1.5, showfliers=True, ax=ax[0])
sns.violinplot(data=d, y="activity", x="lw_y", order=order,
               inner="quart", cut=0, ax=ax[1])
fig.tight_layout()
plt.show()
~~~

### Как читать коробку

Линия внутри — медиана. Грани — Q1 и Q3, расстояние между ними — IQR. Усы заканчиваются на крайних наблюдениях, попавших в границы Q1 − 1,5 IQR и Q3 + 1,5 IQR. Точки дальше — кандидаты для проверки. При нахождении нескольких режимов активности в одной группе длинные хвосты закономерны.

**Скрипка** добавляет форму плотности. Ширина показывает локальную концентрацию. Сравнивать по ней число строк без оговорки о нормировке нельзя. `cut=0` ограничивает рисунок наблюдаемыми границами. Два расширения могут указывать на смесь процессов, проверь гистограммой.

~~~python
sns.boxenplot(data=d, y="activity", x="la_y", order=order)
plt.show()
print(d.groupby("activity").la_y.agg(["size","median","std"]))
~~~

**Boxenplot** показывает дополнительные хвостовые квантили и пригоден при большом числе наблюдений. Если по семь точек на класс, покажи сами точки. Сравнение проводи на общей шкале. При сильном перекрытии медианных диапазонов попробуй вторую ось и посмотри на двумерное облако.

## Пчелиный рой, полосы и наложение

![Случайный сдвиг и пчелиный рой](../images/swarm.png)

В `stripplot` сдвиг по категориальной оси случайный, одинаковые значения могут закрывать друг друга. В [swarmplot](https://seaborn.pydata.org/generated/seaborn.swarmplot.html) алгоритм размещает точки рядом без перекрытия, пока хватает места. Высота точки остаётся измерением. Ширина роя меняется с размером маркера.

~~~python
tiny = pd.concat([v.sample(min(40,len(v)), random_state=42)
                  for _,v in d.groupby("activity",observed=True)])
fig, (a,b) = plt.subplots(1,2,figsize=(13,4))
sns.stripplot(data=tiny,y="activity",x="lw_y",jitter=.22,
              size=4,alpha=.6,order=order,ax=a)
sns.boxplot(data=d,y="activity",x="lw_y",color="#dce8ee",
            showfliers=False,order=order,ax=b)
sns.swarmplot(data=tiny,y="activity",x="lw_y",order=order,
              color="#075b70",size=3,ax=b)
fig.tight_layout()
plt.show()
~~~

### Если пишет, что часть точек не размещена

Сначала уменьши size до 2–3 и увеличь высоту горизонтального графика. Потом сократи подвыборку или используй strip с прозрачностью. Не скрывай предупреждение до диагностики. Для двух категорий внутри каждого класса подойдёт `hue="gender", dodge=True`, если gender действительно присутствует в переданном DataFrame.

**Подпись.** «Коробки рассчитаны по всем обучающим записям. Поверх них показано до 40 случайных строк на класс с seed 42». Выравнивание числа точек сделано только для читаемости. О реальном дисбалансе суди по исходным счётчикам.

## Рассеяние, регрессия и hexbin

![Линейный тренд и плотность по сетке](../images/scatter.png)

~~~python
fig, (a,b) = plt.subplots(1,2,figsize=(12,4))
sns.scatterplot(data=d,x="lw_x",y="lw_y",hue="activity",
                s=12,alpha=.4,linewidth=0,ax=a)
sns.regplot(data=d,x="lw_x",y="lw_y",scatter=False,
            ci=None,color="black",ax=a)
h = b.hexbin(d.lw_x,d.lw_y,gridsize=28,mincnt=1,cmap="viridis")
fig.colorbar(h,ax=b,label="Число записей")
b.set(xlabel="lw_x, g",ylabel="lw_y, g")
fig.tight_layout()
plt.show()
~~~

**Как объяснить наклон.** Проверь, сохраняется ли направление внутри классов. Сильная общая корреляция бывает следствием разных центров групп. Прямая `regplot` по всем строкам не учитывает отдельные группы. Для отдельных прямых используй `sns.lmplot(data=d,x="lw_x",y="lw_y",col="activity",col_wrap=2,ci=None)`.

**Перекрытие.** Когда видишь сплошное пятно, уменьши s, увеличь прозрачность либо перейди к hexbin. Параметр `mincnt=1` скрывает пустые ячейки. `bins="log"` помогает при разнице частот на порядки. Подпиши логарифмическую шкалу.

~~~python
for label, v in d.groupby("activity"):
    print(label, v.lw_x.corr(v.lw_y, method="spearman"))
~~~

Цвет часто лучше размера точки кодирует класс. Площадь круга трудно сравнивать количественно. При печати продублируй категорию стилем маркера `style="activity"`. График с 32 цветами участников лучше заменить панелями для нескольких заранее выбранных людей.

## Частоты, доли и состав категорий

![Число строк и нормированные доли](../images/bars.png)

~~~python
fig, (a,b) = plt.subplots(1,2,figsize=(12,4))
counts = d.activity.value_counts()
bars = a.barh(counts.index, counts.values, color="#08778a")
a.bar_label(bars, padding=3)
a.set_xlim(0,counts.max()*1.18)
a.set_xlabel("Записей")
q = pd.qcut(d.la_y,4,duplicates="drop")
mix = pd.crosstab(q,d.activity,normalize="index")
mix.plot.bar(stacked=True,ax=b,rot=20)
b.set_ylabel("Доля внутри интервала")
b.legend(bbox_to_anchor=(1,1))
fig.tight_layout()
plt.show()
~~~

| Вопрос | Код | Значение высоты |
|---|---|---|
| Сколько строк | `sns.countplot(data=d,y="activity")` | Число записей |
| Каково среднее | `sns.barplot(data=d,y="activity",x="la_y",errorbar=None)` | Среднее по строкам |
| Сколько людей | `d.groupby("activity").subj_id.nunique().plot.barh()` | Уникальные ID |
| Какой состав | `pd.crosstab(q,d.activity,normalize="index")` | Сумма каждой строки равна 1 |

**Правило знаменателя.** В столбике из 10 человек и в столбике из 1 000 высота 80% выглядит одинаково уверенно. Подпиши n. Если один участник дал больше записей, средняя по строкам сильнее учитывает его. Для равного веса участников сначала агрегируй по человеку.

Круговая диаграмма `counts.plot.pie(autopct="%.1f%%",ylabel="")` годится для нескольких частей одного целого. Небольшие различия и длинные названия легче сравнить горизонтальными столбцами. Начинай ось длины столбца от нуля.

## Тепловые карты и матрицы

![Корреляции и пропуски](../images/heat.png)

~~~python
M = Z.corr(method="spearman")
mask = np.triu(np.ones(M.shape,dtype=bool))
fig, ax = plt.subplots(figsize=(9,7))
sns.heatmap(M,mask=mask,cmap="vlag",vmin=-1,vmax=1,center=0,
            annot=True,fmt=".2f",annot_kws={"size":8},
            square=True,ax=ax)
ax.set_title("Спирмен · только train")
fig.tight_layout()
plt.show()
~~~

### Палитра задаёт смысл

| Матрица | Палитра и пределы | Как читать |
|---|---|---|
| Корреляция | Расходящаяся −1…1, центр 0 | Цвета показывают разные знаки |
| MI, частоты | Последовательная от 0 | Силу сравнивать в одном методе |
| Доля ошибок | Последовательная 0…1 | Указать направление нормировки |
| NA | Два фиксированных цвета | Выделить пропуски и сказать, как отсортированы строки |

~~~python
top = M.mask(mask).stack()
print(top.reindex(top.abs().sort_values(ascending=False).index).head())
sns.clustermap(M, cmap="vlag", center=0, vmin=-1,vmax=1,figsize=(7,7))
plt.show()
~~~

`clustermap` группирует профили близких строк и колонок. Удаляй константные поля до расчёта корреляции, иначе появятся NaN. Дендрограмма зависит от метрики и метода объединения. Простой `heatmap` с фиксированным порядком удобнее для сопоставления Pearson и Spearman. Не ставь аннотации в 100 × 100, выбери подматрицу.

## Линии, окна, лаги и Q–Q

![Временной ряд и квантильный график](../images/time.png)

~~~python
from scipy import stats
one = d.loc[d.subj_id.eq(d.subj_id.iloc[0])].sort_values("time_s")
print(one.time_s.diff().describe())
fig, (a,b) = plt.subplots(1,2,figsize=(11,4))
a.scatter(one.time_s, one.lw_y,s=11)
a.set(xlabel="Секунды от запуска",ylabel="lw_y, g")
stats.probplot(d.lw_y,dist="norm",plot=b)
fig.tight_layout()
plt.show()
~~~

В учебной выгрузке пропуски между моментами могут быть длинными. Соединённая линия намекнёт на траекторию, которую никто не измерял. На рисунке слева искусственный равномерный ряд. На реальных данных выше специально показаны точки.

~~~python
# Только для упорядоченных последовательных наблюдений
v = one.set_index("time_s").lw_y
past_mean = v.shift(1).rolling(5,min_periods=3).mean()
past_std = v.shift(1).rolling(5,min_periods=3).std()
print(v.autocorr(lag=1))
~~~

`rolling(5)` означает пять строк. Для пяти секунд нужен временной индекс и `rolling("5s")`. Сначала разбей по устройствам и сеансам. При прогнозе будущего интервал должен заканчиваться до цели. `center=True` заглядывает вперёд. Автокорреляция по соседним нерегулярным записям не равна корреляции через фиксированную секунду.

**Q–Q.** Приближение точек к прямой говорит о похожей форме распределений. Изгиб концов указывает на отличия хвостов. Нормальность сырой оси не обязательна для случайного леса. Для линейной регрессии отдельно анализируют остатки.

## Интервалы, плотность и панели

![Доли распределения и двумерный KDE](../images/more.png)

~~~python
fig, (a,b) = plt.subplots(1,2,figsize=(13,4))
sns.pointplot(data=d,x="lw_y",y="activity",estimator=np.median,
              errorbar=("pi",50),linestyles="none",ax=a)
sns.kdeplot(data=d,x="lw_x",y="lw_y",levels=8,
            fill=True,cmap="Blues",ax=b)
fig.tight_layout()
plt.show()
~~~

`errorbar=("pi",50)` показывает центральные 50% наблюдений. `("ci",95)` показывает интервал оценки статистики, `"sd"` — стандартное отклонение. Это разные вопросы. Для повторных измерений обычный bootstrap по строкам даёт слишком уверенный вывод, используй группы или сводку по людям.

~~~python
tiny = d.sample(min(350,len(d)),random_state=42)
sns.pairplot(tiny,vars=["lw_x","lw_y","la_y"],hue="activity",
             corner=True,diag_kind="hist",plot_kws={"s":10,"alpha":.6})
plt.show()
sns.jointplot(data=tiny,x="lw_x",y="lw_y",kind="hex")
plt.show()
g = sns.displot(data=tiny,x="lw_y",col="activity",col_wrap=2,
                bins=18,height=2.3)
g.set_axis_labels("lw_y, g","Частота")
plt.show()
~~~

Функции `pairplot`, `jointplot`, `catplot`, `relplot` и `displot` создают собственную фигуру. Не передавай им ax. На 12 признаках pairplot строит до 144 панелей. Для срочной работы оставь три сильные оси и 300–500 строк. Вариант `kind="hex"` в jointplot используй без hue.

## Plotly и дополнительные представления

Plotly полезен для поиска конкретных точек и переключения классов. В отчёте оставь и статическую версию ключевого вывода, чтобы её можно было открыть без интерактивного окружения. Проверь наличие plotly до импорта.

~~~python
import plotly.express as px
small = d.sample(min(600,len(d)), random_state=42)
fig = px.scatter(small, x="lw_x", y="lw_y", color="activity",
                 hover_data=["la_y"], opacity=.62,
                 labels={"lw_x":"Запястье X, g","lw_y":"Запястье Y, g"})
fig.update_layout(template="plotly_white",legend_title_text="Класс")
fig.show()
# Самодостаточный локальный HTML, если такой формат разрешён
# fig.write_html("points.html", include_plotlyjs=True)
~~~

| Задача | Рецепт | Ограничение |
|---|---|---|
| Динамика | `px.line(one,x="time_s",y="lw_y")` | Сначала сортировка и проверка разрывов |
| Три оси | `px.scatter_3d(small,x="la_x",y="la_y",z="la_z",color="activity")` | Поворот важен, печать скрывает точки |
| Распределение | `px.box(small,x="activity",y="lw_y",points="outliers")` | Обозначить сокращение выборки |
| Плотность | `px.density_heatmap(small,x="la_x",y="la_y")` | Цвет передаёт частоты |
| Матрица | `px.imshow(Z.corr(),zmin=-1,zmax=1,color_continuous_scale="RdBu_r")` | Числа читаются при наведении |
| Сравнение профилей | `pd.plotting.parallel_coordinates(small[["lw_x","lw_y","activity"]],"activity")` | Сначала привести шкалы, ограничить число линий |

**Как выбирать третий график.** Если уже есть гистограмма и boxplot одной оси, добавь парный scatter с цветом класса. Он отвечает на новый вопрос о комбинации признаков. Три разных способа нарисовать одну корреляцию не являются тремя методами расчёта связи.
