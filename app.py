import io, json, os
import pandas as pd
import streamlit as st
import altair as alt
from openai import OpenAI

st.set_page_config(page_title="Табличный ассистент", page_icon="🗂️", layout="wide")

# ---------- Настройки API ----------
BASE_URL = st.secrets.get("BASE_URL", os.getenv("BASE_URL", "https://llm.api.cloud.yandex.net/compatible-mode/v1"))
API_KEY  = st.secrets.get("API_KEY",  os.getenv("API_KEY", ""))
FOLDER_ID = st.secrets.get("FOLDER_ID", os.getenv("FOLDER_ID", ""))
MODEL = st.secrets.get("MODEL", os.getenv("MODEL", "yandexgpt-5.1"))
if "://" not in MODEL and FOLDER_ID:
    MODEL = f"gpt://{FOLDER_ID}/{MODEL}"

SYSTEM_PROMPT = """Ты — ассистент по таблицам. Пользователь присылает таблицы и просьбы.
Отвечай СТРОГО одним JSON-объектом без другого текста:
{"ops": [...], "text": "краткое объяснение по-русски"}

Доступные операции (можно несколько подряд в списке ops):
{"op":"new_table","columns":["A","B"],"rows":[["a",1]]} — создать таблицу с нуля
{"op":"add_column","name":"X","values":[...]} — добавить колонку; values той же длины, что таблица, или null
{"op":"compute","name":"X","expr":"Цена * Количество"} — вычисляемая колонка (pandas eval)
{"op":"rename_column","from":"Старое","to":"Новое"}
{"op":"drop_column","columns":["A"]}
{"op":"fill_na","column":"A","value":0}
{"op":"set_value","column":"A","where":"Цена > 100","value":0} — where это pandas query; без where меняется вся колонка
{"op":"filter","query":"Цена > 100 and Город == \\'Москва\\'"}
{"op":"sort","by":["Цена"],"ascending":false}
{"op":"groupby_agg","by":["Категория"],"aggs":{"Цена":"sum","id":"count"}} — sum/mean/count/min/max/median
{"op":"drop_duplicates","subset":["id"]}
{"op":"head","n":10}
{"op":"astype","column":"Цена","dtype":"float64"} — int64, float64, str, datetime
{"op":"pivot","index":["Месяц"],"columns":["Категория"],"values":["Сумма"],"aggfunc":"sum"} — сводная таблица
{"op":"merge","table":"имя_другой_таблицы","on":["id"],"how":"inner"} — join с другой загруженной таблицей; how: inner/left/right/outer
{"op":"plot","kind":"bar","x":"Товар","y":["Сумма"],"title":"Продажи"} — kind: bar/line/area/scatter/pie; y может быть списком
{"op":"describe"} — показать описательную статистику активной таблицы
{"op":"rename_table","to":"Новое имя"}

Правила:
- Имена колонок с пробелами внутри query/expr берите в обратные кавычки: `Единица измерения`
- Даты в файлах — формат ДД.ММ.ГГГГ; при astype datetime учитывайте это
- Если таблиц нет вообще или пользователь просит новую — ВСЕГДА начинайте со списка из new_table
- Для "построй график/диаграмму" используйте plot с подходящим kind
- Не выдумывайте несуществующие колонки; если данных не хватает — скажите об этом в text
"""

def extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {"ops": [], "text": text}
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {"ops": [], "text": text}

def safe_astype(s: pd.Series, dt: str) -> pd.Series:
    if dt == "datetime":
        return pd.to_datetime(s, dayfirst=True, errors="coerce")
    if dt in ("int64", "float64"):
        return pd.to_numeric(s, errors="coerce")
    return s.astype(dt)

AGG_FUNCS = {"sum": "sum", "mean": "mean", "count": "count",
             "min": "min", "max": "max", "median": "median"}

def apply_ops(df, ops, tables):
    log, extras = [], []
    for op in ops:
        name = op.get("op")
        try:
            if name == "new_table":
                df = pd.DataFrame(op.get("rows", []), columns=op.get("columns"))
            elif name == "add_column":
                df[op["name"]] = op.get("values")
            elif name == "compute":
                df = df.assign(**{op["name"]: df.eval(op["expr"])})
            elif name == "rename_column":
                df = df.rename(columns={op["from"]: op["to"]})
            elif name == "drop_column":
                df = df.drop(columns=op["columns"])
            elif name == "fill_na":
                df[op["column"]] = df[op["column"]].fillna(op.get("value"))
            elif name == "set_value":
                idx = df.query(op["where"]).index if op.get("where") else df.index
                df.loc[idx, op["column"]] = op["value"]
            elif name == "filter":
                df = df.query(op["query"]).reset_index(drop=True)
            elif name == "sort":
                df = df.sort_values(by=op["by"], ascending=op.get("ascending", True)).reset_index(drop=True)
            elif name == "groupby_agg":
                aggs = {k: AGG_FUNCS.get(v, v) for k, v in op["aggs"].items()}
                df = df.groupby(op["by"], dropna=False).agg(aggs).reset_index()
            elif name == "drop_duplicates":
                df = df.drop_duplicates(subset=op.get("subset")).reset_index(drop=True)
            elif name == "head":
                df = df.head(op.get("n", 10)).reset_index(drop=True)
            elif name == "astype":
                df[op["column"]] = safe_astype(df[op["column"]], op["dtype"])
            elif name == "pivot":
                func = AGG_FUNCS.get(op.get("aggfunc", "sum"), "sum")
                df = df.pivot_table(index=op["index"], columns=op.get("columns"),
                                    values=op.get("values"), aggfunc=func).reset_index()
            elif name == "merge":
                other = tables.get(op["table"])
                if other is None:
                    log.append(f"Таблица «{op['table']}» не найдена")
                else:
                    df = df.merge(other, on=op["on"], how=op.get("how", "inner"))
            elif name == "rename_table":
                extras.append({"type": "rename_table", "to": op["to"]})
            elif name == "plot":
                extras.append({"type": "plot", **{k: v for k, v in op.items() if k != "op"}})
            elif name == "describe":
                extras.append({"type": "describe"})
            else:
                log.append(f"Неизвестная операция: {name}")
        except Exception as e:
            log.append(f"Ошибка в «{name}»: {e}")
    return df, log, extras

def tables_summary(tables: dict, active: str) -> str:
    parts = []
    for name, df in tables.items():
        mark = " (АКТИВНАЯ)" if name == active else ""
        cols = "; ".join(f"{c} ({df[c].dtype})" for c in df.columns)
        parts.append(f"Таблица «{name}»{mark}, {len(df)} строк\nКолонки: {cols}\nПервые 5 строк (CSV):\n{df.head(5).to_csv(index=False)}")
    return "\n\n".join(parts)

def render_plot(spec: dict, df: pd.DataFrame):
    kind, x = spec.get("kind", "bar"), spec.get("x")
    y = spec.get("y") or []
    if isinstance(y, str):
        y = [y]
    title = spec.get("title") or "График"
    st.subheader("📈 " + title)
    try:
        if kind == "pie":
            if not x or not y:
                st.warning("Для круговой диаграммы нужны x (имена) и y (числа)")
                return
            chart = alt.Chart(df).mark_arc().encode(
                theta=alt.Theta(field=y[0], type="quantitative"),
                color=alt.Color(field=x, type="nominal"),
                tooltip=[x, y[0]])
            st.altair_chart(chart, use_container_width=True)
        elif kind == "scatter":
            st.scatter_chart(df, x=x, y=y, use_container_width=True)
        else:
            data = df.set_index(x)[y] if x else df[y]
            {"bar": st.bar_chart, "line": st.line_chart, "area": st.area_chart}[kind](data, use_container_width=True)
    except Exception as e:
        st.error(f"Не удалось построить график: {e}")

def read_table(file) -> pd.DataFrame:
    lname = file.name.lower()
    if lname.endswith(("xlsx", "xls")):
        return pd.read_excel(file)
    raw = file.read()
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")
    sep = "\t" if lname.endswith("tsv") else None
    return pd.read_csv(io.StringIO(text), sep=sep, engine="python")

DEMO = pd.DataFrame({
    "Товар": ["Кофе", "Чай", "Сахар", "Молоко", "Хлеб", "Крупа"],
    "Категория": ["Напитки", "Напитки", "Бакалея", "Молочное", "Бакалея", "Бакалея"],
    "Цена": [450, 180, 65, 90, 45, 120],
    "Количество": [12, 30, 50, 24, 40, 18],
    "Месяц": ["Декабрь"] * 6,
})

# ---------- Состояние ----------
for key, default in {"tables": {}, "active": None, "undo": [],
                     "messages": [], "view": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- Боковая панель ----------
with st.sidebar:
    st.title("🗂️ Табличный ассистент")
    if not API_KEY:
        st.warning("Не задан API_KEY: добавьте его в secrets.")
    if st.button("🔌 Проверить связь с моделью"):
        try:
            client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60)
            r = client.chat.completions.create(model=MODEL,
                messages=[{"role": "user", "content": "Ответь одним словом: работает?"}], temperature=0.0)
            st.success("Модель отвечает: " + r.choices[0].message.content.strip()[:80])
        except Exception as e:
            st.error(f"Ошибка связи: {e}")

    file = st.file_uploader("Загрузите CSV, TSV или XLSX", type=["csv", "tsv", "xlsx"])
    if file is not None and file.name not in st.session_state.tables:
        try:
            st.session_state.tables[file.name] = read_table(file)
            st.session_state.active = file.name
        except Exception as e:
            st.error(f"Не удалось прочитать файл: {e}")

    c1, c2 = st.columns(2)
    if c1.button("🧪 Демо-таблица", use_container_width=True):
        st.session_state.tables["Продажи (демо)"] = DEMO.copy()
        st.session_state.active = "Продажи (демо)"
    if c2.button("🗑️ Сбросить всё", use_container_width=True):
        st.session_state.tables, st.session_state.active = {}, None
        st.session_state.undo, st.session_state.messages, st.session_state.view = [], [], []

    if st.session_state.tables:
        if st.session_state.active not in st.session_state.tables:
            st.session_state.active = list(st.session_state.tables)[0]
        st.session_state.active = st.selectbox("Активная таблица", list(st.session_state.tables),
                                               index=list(st.session_state.tables).index(st.session_state.active))
        if st.button("↩️ Отменить последнее действие") and st.session_state.undo:
            tbl_name, prev_df = st.session_state.undo.pop()
            st.session_state.tables[tbl_name] = prev_df
            st.session_state.view = None
            st.rerun()
        if st.button("❌ Удалить активную таблицу"):
            del st.session_state.tables[st.session_state.active]
            st.session_state.undo = [u for u in st.session_state.undo if u[0] != st.session_state.active]
            st.session_state.active = list(st.session_state.tables)[0] if st.session_state.tables else None
            st.session_state.view = None
            st.rerun()

    with st.expander("💡 Примеры команд"):
        st.markdown("""- создай бюджет на месяц с колонками Категория, План, Факт
- добавь колонку Сумма = Цена × Количество
- отсортируй по убыванию Суммы
- построй столбчатую диаграмму Суммы по Товарам
- круговая диаграмма долей по Категориям
- сделай сводную: месяцы по строкам, категории по столбцам, суммы
- покажи статистику по числовым колонкам
- объедини с таблицей «Поставщики» по колонке id""")

# ---------- Основная область ----------
st.title("Работа с таблицей")
if not st.session_state.tables:
    st.info("Загрузите файл слева или нажмите «🧪 Демо-таблица» — или попросите модель создать таблицу с нуля в чате.")
else:
    df = st.session_state.tables[st.session_state.active]

    view = st.session_state.view
    if view and view.get("type") == "plot" and st.session_state.active in st.session_state.tables:
        render_plot(view, df)
    if view and view.get("type") == "describe":
        st.subheader("📊 Описательная статистика")
        st.dataframe(df.describe(include="all"), use_container_width=True)

    st.dataframe(df, use_container_width=True)

    with st.expander("✏️ Редактировать вручную"):
        edited = st.data_editor(df, key=f"ed_{st.session_state.active}", num_rows="dynamic",
                                use_container_width=True)
        if not edited.equals(df):
            st.session_state.undo.append((st.session_state.active, df.copy()))
            st.session_state.tables[st.session_state.active] = edited
            st.rerun()

    b1, b2 = st.columns(2)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    b1.download_button("⬇️ Скачать .xlsx", buf.getvalue(), file_name="table.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b2.download_button("⬇️ Скачать .csv", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="table.csv", mime="text/csv")

# ---------- Чат с моделью ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

if prompt := st.chat_input("Что сделать с таблицей? Например: «создай бюджет на месяц»"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    user_msg = prompt
    if st.session_state.tables:
        user_msg += "\n\nДоступные таблицы:\n" + tables_summary(st.session_state.tables, st.session_state.active)

    history = st.session_state.messages[-8:]
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages += [{"role": m["role"], "content": m["content"]} for m in history]
    api_messages.append({"role": "user", "content": user_msg})

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Модель думает…"):
                resp = client.chat.completions.create(model=MODEL, messages=api_messages, temperature=0.2)
            parsed = extract_json(resp.choices[0].message.content)
            answer, ops = parsed.get("text", ""), parsed.get("ops", [])
            if ops:
                if st.session_state.active is None:
                    st.session_state.active = "Новая таблица"
                    st.session_state.tables[st.session_state.active] = pd.DataFrame()
                st.session_state.undo.append((st.session_state.active,
                                              st.session_state.tables[st.session_state.active].copy()))
                st.session_state.view = None
                new_df, log, extras = apply_ops(st.session_state.tables[st.session_state.active],
                                                ops, st.session_state.tables)
                st.session_state.tables[st.session_state.active] = new_df
                for ex in extras:
                    if ex["type"] == "plot":
                        st.session_state.view = ex
                    elif ex["type"] == "describe":
                        st.session_state.view = ex
                    elif ex["type"] == "rename_table" and ex.get("to"):
                        st.session_state.tables[ex["to"]] = st.session_state.tables.pop(st.session_state.active)
                        st.session_state.active = ex["to"]
                if log:
                    answer += "\n⚠️ " + "; ".join(log)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"❌ Ошибка API: {type(e).__name__}: {e}"})
            st.rerun()
