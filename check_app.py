"""После обучения: python check_app.py. Исходные данные не изменяются."""
from io import BytesIO
from pathlib import Path
import joblib
import pandas as pd
from app import MODEL, parse_csv, predict_table, export_csv

bundle = joblib.load(MODEL)
cols = bundle["features"]
src = Path("result/C/example.csv")
if not src.exists():
    src = Path("example.csv")
frame = pd.read_csv(src, dtype={"subj_id":"string"})
frame = pd.concat([frame,frame.iloc[:1]],ignore_index=True)
frame.loc[[0, len(frame)-1], "subj_id"] = "001"
for sep in [",", "$", ";", "\t"]:
    blob = frame[frame.columns[::-1]].to_csv(index=False,sep=sep).encode("utf-8-sig")
    ids, X = parse_csv(blob,cols)
    assert list(X) == cols and ids.iloc[0] == "001"
    for grouped in [True,False]:
        out = predict_table(bundle,ids,X,grouped)
        again = pd.read_csv(BytesIO(export_csv(out)),dtype={"subj_id":"string"})
        assert list(again) == ["subj_id","predict"]
        assert len(again) == (ids.nunique() if grouped else len(frame))
        assert again.subj_id.iloc[0] == "001"
        assert set(again.predict).issubset(bundle["classes"])
for wrong in [b"", b"subj_id,bad\n0,1", b"id,id\n1,1", b"x,y\n1,2,3",
              frame.iloc[:0].to_csv(index=False).encode(),
              frame.assign(subj_id=" ").to_csv(index=False).encode(),
              frame.assign(lw_x="bad").to_csv(index=False).encode(),
              frame.assign(lw_x="inf").to_csv(index=False).encode(),
              frame.assign(**dict.fromkeys(cols, "")).to_csv(index=False).encode()]:
    try:
        parse_csv(wrong,cols)
    except ValueError:
        continue
    raise AssertionError("Ошибка проверки CSV")
print("OK · 4 разделителя, оба режима, ID, порядок, экспорт, 9 некорректных входов")
