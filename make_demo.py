"""Создаёт изолированную учебную папку demo/ с синтетическими данными."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
dest = base / "demo"
if dest.exists():
    raise SystemExit("Папка demo уже существует. Она оставлена без изменений.")
folder = dest / "input"
folder.mkdir(parents=True)
for filename in ["app.py","train.py","check_app.py","Start.ipynb","requirements.txt"]:
    shutil.copyfile(base / filename, dest / filename)

rng = np.random.default_rng(42)
names = ["walking","driving","non-study activity","descending stairs","ascending stairs"]
cols = [f"{s}_{k}" for s in ["lw","lh","la","ra"] for k in "xyz"]
centers = rng.normal(0,.35,(5,12))
rows = []
for number in range(25):
    bias = rng.normal(0,.15,12)
    person = [f"demo{number:02}",rng.choice(["male","female"]),int(rng.integers(22,60)),
              int(rng.integers(60,77)),int(rng.integers(110,200)),
              rng.choice(["group_a","group_b","group_c"]),int(rng.random()>.12)]
    time = 0
    for j,label in enumerate(names):
        for _ in range(6 if j>=3 else 12):
            time += int(rng.integers(1,10))
            values = np.round(centers[j]+bias+rng.normal(0,.49,12),3)
            rows.append([time,*values,*person,label])
df = pd.DataFrame(rows,columns=["time_s",*cols,"subj_id","gender","age",
                             "height_in","weight_lbs","race","right_handed","activity"])
df = pd.concat([df,df.iloc[[0]]],ignore_index=True).sample(frac=1,random_state=42)
y = df.pop("activity")
df.to_csv(folder/"data_prep.csv",index=False)
df[cols] = df[cols].mask(rng.random((len(df),len(cols)))<.04)
df.loc[df.index[-1],cols] = df[cols].iloc[-1].fillna(0)
df.loc[df.index.max(),cols] = df.loc[0,cols].to_numpy()
df.to_csv(folder/"data.csv",index=False,sep="$")
y.to_csv(folder/"labels.csv",index=False)
print("Только для тренировки. Данные искусственные. Перейди в demo и открой Start.ipynb.")
