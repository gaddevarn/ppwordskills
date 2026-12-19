"""Автономная галерея. python gallery.py создаёт PNG в result/gallery без CSV."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

OUT = Path("result/gallery")
OUT.mkdir(parents=True,exist_ok=True)
rng = np.random.default_rng(42)
# Синтетические числа только для демонстрации формы графиков.
order = ["ходьба","спуск","вождение","прочее"]
pal = ["#066e81","#da692c","#4d54a4","#499368"]
sns.set_theme(style="whitegrid",font_scale=.98,rc={
    "axes.spines.right":False,"axes.spines.top":False,
    "grid.color":"#e6edef","axes.edgecolor":"#b3c5ca",
    "axes.labelcolor":"#254355","text.color":"#143449"})
sns.set_palette(pal)
ix = rng.choice(4,700,p=[.31,.14,.29,.26])
d = pd.DataFrame({"activity":np.array(order)[ix],
    "lw_y":rng.normal(np.array([-.93,-.62,.45,-.18])[ix],
                      np.array([.3,.46,.17,.55])[ix]),
    "lh_z":rng.normal(-.3,.19,700),
    "la_y":rng.gamma(3,.3,700), "ra_x":rng.normal(0,.7,700)})
d["lw_x"] = -.57*d.lw_y + rng.normal(0,.32,700)
small = pd.concat([d[d.activity==k].sample(30,random_state=42) for k in order])

def pair():
    return plt.subplots(1,2,figsize=(11,3.55),layout="constrained")
def save(fig,key,left,right):
    for ax,t in zip(fig.axes[:2],(left,right)):
        ax.set_title(t,loc="left",weight="bold",pad=10,fontsize=12)
        ax.tick_params(labelsize=9)
    fig.savefig(OUT/f"{key}.png", dpi=155,facecolor="white")
    plt.close(fig)

fig,(a,b)=pair()
sns.histplot(d.lw_y,bins=28,kde=True,ax=a)
a.set(xlabel="lw_y, g",ylabel="Число записей")
sns.ecdfplot(data=d,x="lw_y",hue="activity",hue_order=order,ax=b)
b.set(xlabel="lw_y, g",ylabel="Накопленная доля")
save(fig,"dist","Гистограмма и плотность","Эмпирическая функция распределения")

fig,(a,b)=pair()
sns.boxplot(data=d,x="activity",y="lw_y",order=order,color="#86c8cc",ax=a)
sns.violinplot(data=d,x="activity",y="lw_y",order=order,cut=0,inner="quart",
               color="#84bdcc",ax=b)
for ax in [a,b]: ax.set(xlabel="",ylabel="lw_y, g")
save(fig,"box","Медиана, квартили и точки за усами","Плотность внутри группы")

fig,(a,b)=pair()
np.random.seed(42)
sns.stripplot(data=small,x="activity",y="lw_y",order=order,jitter=.22,
              color=pal[0],alpha=.68,size=5,ax=a)
sns.swarmplot(data=small,x="activity",y="lw_y",order=order,
              color=pal[1],size=4,ax=b)
for ax in [a,b]: ax.set(xlabel="",ylabel="lw_y, g")
save(fig,"swarm","Strip · случайный сдвиг точек","Swarm · пчелиный рой")

fig,(a,b)=pair()
sns.scatterplot(data=d,x="lw_x",y="lw_y",hue="activity",alpha=.65,
                hue_order=order,ax=a,s=18,linewidth=0)
a.legend(fontsize=8,loc="upper right")
sns.regplot(data=d,x="lw_x",y="lw_y",ax=a,scatter=False,color="#243449",ci=None)
hexes=b.hexbin(d.lw_x,d.lw_y,gridsize=19,mincnt=1,cmap="viridis")
fig.colorbar(hexes,ax=b,label="Число точек")
for ax in [a,b]: ax.set(xlabel="lw_x, g",ylabel="lw_y, g")
save(fig,"scatter","Облако и общая прямая","Плотность наблюдений в ячейках")

fig,(a,b)=pair()
cnt=d.activity.value_counts().reindex(order)
bars=a.bar(order,cnt,color=pal)
a.bar_label(bars,padding=2)
a.set(ylim=(0,cnt.max()*1.23),ylabel="Число записей")
q = pd.qcut(d.la_y,4,labels=["Q1","Q2","Q3","Q4"])
p = pd.crosstab(q,d.activity,normalize="index")[order]
p.plot.bar(stacked=True,ax=b,rot=0,width=.8,color=pal)
b.legend(ncol=2,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.13))
b.set(xlabel="",ylabel="Доля")
save(fig,"bars","Численность классов","Состав квартилей la_y")

fig,(a,b)=pair()
num=d.select_dtypes("number")
corr=num.corr(method="spearman")
sns.heatmap(corr,annot=True,fmt=".2f",cmap="vlag",vmin=-1,vmax=1,
            center=0,ax=a,square=True,cbar=False)
miss=num.iloc[:75].copy()
miss=miss.mask(rng.random(miss.shape)<.1)
sns.heatmap(miss.isna().T,cmap=["#e3eff4","#bd4727"],cbar=False,ax=b,xticklabels=False)
b.set_xlabel("Запись в порядке загрузки")
save(fig,"heat","Ранговая корреляция","Пустые ячейки выделены оранжевым")

fig,(a,b)=pair()
t=np.arange(130)/20
wave=pd.Series(np.sin(t*5)+rng.normal(0,.32,len(t)))
a.plot(t,wave,alpha=.55,label="Сигнал")
a.plot(t,wave.rolling(5).mean(),color=pal[1],lw=2,label="Среднее за 5 точек")
a.set(xlabel="Время, с",ylabel="Ускорение, g")
a.legend(fontsize=9)
stats.probplot(d.lw_y,plot=b)
b.get_lines()[0].set(color=pal[0],markersize=3)
b.get_lines()[1].set(color=pal[1])
b.set(xlabel="Теоретические квантили",ylabel="Значения lw_y")
save(fig,"time","Ряд одного датчика","Q–Q · сравнение с нормальным")

fig,(a,b)=pair()
sns.pointplot(data=d,x="activity",y="lw_y",order=order,estimator=np.median,
              errorbar=("pi",50),ax=a,linestyles="none")
a.set(xlabel="",ylabel="lw_y, g")
sns.kdeplot(data=d,x="lw_x",y="lw_y",fill=True,levels=9,cmap="Blues",ax=b)
b.set(xlabel="lw_x, g",ylabel="lw_y, g")
save(fig,"more","Медиана и центральные 50%","Двумерная плотность")
print(OUT.resolve())
