import io, json, os
import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Табличный ассистент", page_icon="🗂️", layout="wide")

# ---------- Настройки API ----------
BASE_URL = st.secrets.get("BASE_URL", os.getenv("BASE_URL", "https://llm.api.cloud.yandex.net/compatible-mode/v1"))
API_KEY  = st.secrets.get("API_KEY",  os.getenv("API_KEY", ""))
FOLDER_ID = st.secrets.get("FOLDER_ID", os.getenv("FOLDER_ID", ""))

MODEL = st.secrets.get("MODEL", os.getenv("MODEL", "yandexgpt-5.1-lite"))
if "://" not in MODEL and FOLDER_ID:
    MODEL = f"gpt://{FOLDER_ID}/{MODEL}"

SYSTEM_PROMPT = """Ты — ассистент по таблицам. Пользователь присылает таблицу и просьбу.
Отвечай СТРОГО одним JSON-объектом без другого текста:
{"ops": [...], "text": "краткое объяснение по-русски"}

Доступные операции:
{"op":"new_table","columns":["A","B"],"rows":[["a",1]]} — создать новую таблицу
{"op":"add_column","name":"X","values":[...]} — добавить колонку; values той же длины, что таблица, или null
{"op":"compute","name":"X","expr":"Цена * Количество"} — вычисляемая колонка по pandas-выражению
{"op":"rename_column","from":"Старое","to":"Новое"}
{"op":"drop_column","columns":["A"]}
{"op":"fill_na","column":"A","value":0}
{"op":"set_value","column":"A","where":"Цена > 100","value":0} — where это pandas query; без where меняется вся колонка
{"op":"filter","query":"Цена > 100 and Город == 'Москва'"}
{"op":"sort","by":["Цена"],"ascending":true}
{"op":"groupby_agg","by":["Категория"],"aggs":{"Цена":"sum","id":"count"}} — группировка; sum/mean/count
{"op":"drop_duplicates","subset":["id"]} — убрать дубли (subset можно опустить)
{"op":"head","n":10} — оставить первые n строк
{"op":"astype","column":"Цена","dtype":"float64"} — dtype: int64, float64, str, datetime

Правила: имена колонок с пробелами в query берите в обратные кавычки; даты — ДД.ММ.ГГГГ; если пользователь хочет таблицу с нуля — используйте new_table."""

def extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {"ops": [], "text": text}
    return json.loads(text[start:end + 1])

def safe_astype(s: pd.Series, dt: str) -> pd.Series:
    if dt == "datetime":
        return pd.to_datetime(s, errors="coerce")
    if dt in ("int64", "float64"):
        return pd.to_numeric(s, errors="coerce")
    return s.astype(dt)

def apply_ops(df: pd.DataFrame, ops: list, tables: dict) -> tuple:
    log = []
    for op in ops:
        name = op.get("op")
        try:
            if name == "new_table":
                df = pd.DataFrame(op.get("rows", []), columns=op.get("columns"))
            elif name == "add_column":
                df[op["name"]] = op.get("values")
            elif name == "rename_column":
                df = df.rename(columns={op["from"]: op["to"]})
            elif name == "drop_column":
                df = df.drop(columns=op["columns"])
            elif name == "fill_na":
                df[op["column"]] = df[op["column"]].fillna(op.get("value"))
            elif name == "set_value":
                if op.get("where"):
                    idx = df.query(op["where"]).index
                    df.loc[idx, op["column"]] = op["value"]
                else:
                    df[op["column"]] = op["value"]
            elif name == "filter":
                df = df.query(op["query"]).reset_index(drop=True)
            elif name == "sort":
                df = df.sort_values(by=op["by"], ascending=op.get("ascending", True)).reset_index(drop=True)
            elif name == "compute":
                df = df.assign(**{op["name"]: df.eval(op["expr"])})
            elif name == "groupby_agg":
                df = df.groupby(op["by"], dropna=False).agg(op["aggs"]).reset_index()
            elif name == "drop_duplicates":
                df = df.drop_duplicates(subset=op.get("subset")).reset_index(drop=True)
            elif name == "head":
                df = df.head(op.get("n", 10)).reset_index(drop=True)
            elif name == "astype":
                df[op["column"]] = safe_astype(df[op["column"]], op["dtype"])
            else:
                log.append(f"Неизвестная операция: {name}")
        except Exception as e:
            log.append(f"Ошибка в «{name}»: {e}")
    return df, log

def tables_summary(tables: dict, active: str) -> str:
    parts = []
    for name, df in tables.items():
        mark = " (АКТИВНАЯ)" if name == active else ""
        cols = "; ".join(f"{c} ({df[c].dtype})" for c in df.columns)
        parts.append(f"Таблица «{name}»{mark}, {len(df)} строк\nКолонки: {cols}\nПервые 5 строк (CSV):\n{df.head(5).to_csv(index=False)}")
    return "\n\n".join(parts)

# ---------- Состояние ----------
if "tables" not in st.session_state:
    st.session_state.tables = {}
if "active" not in st.session_state:
    st.session_state.active = None
if "undo" not in st.session_state:
    st.session_state.undo = []
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Боковая панель ----------
with st.sidebar:
    st.title("🗂️ Табличный ассистент")
    if not API_KEY:
        st.warning("Не задан API_KEY: добавьте его в secrets.toml или переменные окружения.")
    if st.button("🔌 Проверить связь с моделью"):
        try:
            client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
            r = client.chat.completions.create(model=MODEL,
                messages=[{"role": "user", "content": "Ответь одним словом: работает?"}],
                temperature=0.0)
            st.success("Модель отвечает: " + r.choices[0].message.content.strip()[:80])
        except Exception as e:
            st.error(f"Ошибка связи: {e}")
    file = st.file_uploader("Загрузите CSV, TSV или XLSX", type=["csv", "tsv", "xlsx"])
    if file is not None and file.name not in st.session_state.tables:
        if file.name.endswith("xlsx"):
            st.session_state.tables[file.name] = pd.read_excel(file)
        else:
            st.session_state.tables[file.name] = pd.read_csv(file, sep=None, engine="python")
        st.session_state.active = file.name
    if st.session_state.tables:
        st.session_state.active = st.selectbox("Активная таблица", list(st.session_state.tables),
                                               index=list(st.session_state.tables).index(st.session_state.active)
                                               if st.session_state.active in st.session_state.tables else 0)
        if st.button("↩️ Отменить последнее действие") and st.session_state.undo:
            st.session_state.tables[st.session_state.active] = st.session_state.undo.pop()
        if st.button("🗑️ Сбросить всё"):
            st.session_state.tables, st.session_state.active, st.session_state.undo, st.session_state.messages = {}, None, [], []

# ---------- Основная область ----------
st.title("Работа с таблицей")
if not st.session_state.tables:
    st.info("Загрузите таблицу слева — или попросите модель создать её с нуля в чате.")
else:
    df = st.session_state.tables[st.session_state.active]
    st.dataframe(df, use_container_width=True)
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

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [{"role": "user", "content": user_msg}]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Модель думает…"):
                resp = client.chat.completions.create(model=MODEL, messages=api_messages, temperature=0.2)
            parsed = extract_json(resp.choices[0].message.content)
            answer = parsed.get("text", "")
            ops = parsed.get("ops", [])
            if ops:
                if st.session_state.active:
                    st.session_state.undo.append(st.session_state.tables[st.session_state.active].copy())
                new_df, log = apply_ops(st.session_state.tables.get(st.session_state.active), ops,
                                        st.session_state.tables)
                st.session_state.tables[st.session_state.active] = new_df
                if log:
                    answer += "\n⚠️ " + "; ".join(log)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"❌ Ошибка API: {type(e).__name__}: {e}"})
            st.rerun()
