import re
import uuid
from collections import Counter
from io import BytesIO

import streamlit as st

# =====================================================================
# CONFIGURATION
# =====================================================================
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # ~90 Mo (celui que tu as déjà téléchargé)
COLLECTION_NAME = "docs_minilm_v2"
DB_PATH = "./chroma_db"
DEFAULT_LLM = "llama3.2:3b"

st.set_page_config(page_title="Chatbot IA", page_icon="🤖", layout="wide")
st.title("🤖 Chatbot intelligent - Analyse de documents")

STOPWORDS = {
    "les", "des", "est", "une", "que", "qui", "quel", "quelle", "quels",
    "quelles", "dans", "pour", "par", "sur", "avec", "the", "and", "what",
    "are", "was", "how", "much", "many", "combien", "entre", "aux", "ont",
    "sont", "pas", "ton", "tes", "mon", "mes", "year", "annee", "année",
}

# Traduction FR -> EN des mots fréquents (les données sont souvent en anglais)
FR_EN = {
    "consommation": "consumption", "eau": "water", "totale": "total",
    "habitant": "per capita", "industrie": "industrial", "industriel": "industrial",
    "industrielle": "industrial", "agricole": "agricultural", "agriculture": "agricultural",
    "ménages": "household", "menages": "household", "domestique": "household",
    "pluie": "rainfall", "précipitations": "rainfall", "nappes": "groundwater",
    "souterraine": "groundwater", "épuisement": "depletion", "epuisement": "depletion",
    "pénurie": "scarcity", "penurie": "scarcity", "rareté": "scarcity",
    "stress": "scarcity", "niveau": "level", "part": "percent", "pourcentage": "percent",
}
COUNTRIES = {
    "inde": "India", "chine": "China", "usa": "USA", "états-unis": "USA",
    "etats-unis": "USA", "indonésie": "Indonesia", "indonesie": "Indonesia",
    "brésil": "Brazil", "bresil": "Brazil", "russie": "Russia", "mexique": "Mexico",
    "japon": "Japan", "éthiopie": "Ethiopia", "ethiopie": "Ethiopia",
    "philippines": "Philippines", "égypte": "Egypt", "egypte": "Egypt",
    "turquie": "Turkey", "allemagne": "Germany", "thaïlande": "Thailand",
    "thailande": "Thailand", "royaume-uni": "United Kingdom", "france": "France",
    "italie": "Italy", "espagne": "Spain", "maroc": "Morocco", "algérie": "Algeria",
    "algerie": "Algeria", "tunisie": "Tunisia", "arabie": "Saudi Arabia",
    "afrique du sud": "South Africa", "corée du sud": "South Korea",
    "colombie": "Colombia", "birmanie": "Myanmar", "kenya": "Kenya",
    "pakistan": "Pakistan", "nigeria": "Nigeria", "bangladesh": "Bangladesh",
    "vietnam": "Vietnam", "iran": "Iran", "canada": "Canada", "australie": "Australia",
    "argentine": "Argentina", "pérou": "Peru", "perou": "Peru",
}


# =====================================================================
# RESSOURCES EN CACHE
# =====================================================================
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource
def get_client():
    import chromadb
    return chromadb.PersistentClient(path=DB_PATH)


def get_collection():
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def embed(texts):
    model = load_embedding_model()
    return model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


# =====================================================================
# EXTRACTION DU TEXTE
# =====================================================================
def rows_to_passages(df, prefix=""):
    """Tableau : une ligne = un passage lisible avec les noms de colonnes."""
    passages = []
    for i, row in df.iterrows():
        text = prefix + " ; ".join(f"{col}: {val}" for col, val in row.items())
        passages.append((text, f"ligne {i + 2}"))
    return passages


def extract_text(name, data):
    """Retourne une liste de (texte, emplacement)."""
    import pandas as pd

    name = name.lower()
    documents = []

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                documents.append((text, f"page {i + 1}"))

    elif name.endswith(".docx"):
        from docx import Document
        doc = Document(BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        documents.append(("\n".join(parts), "document"))

    elif name.endswith(".txt"):
        documents.append((data.decode("utf-8", errors="replace"), "texte"))

    elif name.endswith(".csv"):
        try:
            df = pd.read_csv(BytesIO(data), sep=None, engine="python")
        except UnicodeDecodeError:
            df = pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="latin-1")
        documents.extend(rows_to_passages(df))

    elif name.endswith(".xlsx"):
        excel = pd.ExcelFile(BytesIO(data))
        for sheet in excel.sheet_names:
            df = pd.read_excel(excel, sheet_name=sheet)
            documents.extend(rows_to_passages(df, prefix=f"Feuille {sheet} ; "))

    else:
        raise ValueError("Format non supporté")

    return documents


def split_text(text, size=1000, overlap=150):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# =====================================================================
# INDEXATION
# =====================================================================
def index_file(collection, name, data, progress=None):
    collection.delete(where={"source": name})  # remplace l'ancienne version

    chunks, metas = [], []
    for text, location in extract_text(name, data):
        parts = [text] if len(text) <= 1000 else split_text(text)
        for part in parts:
            chunks.append(part)
            metas.append({"source": name, "location": location})

    if not chunks:
        raise ValueError("Aucun texte exploitable dans ce fichier.")

    batch = 256
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.add(
            documents=part,
            embeddings=embed(part),
            ids=[str(uuid.uuid4()) for _ in part],
            metadatas=metas[i:i + batch],
        )
        if progress is not None:
            progress.progress(min((i + batch) / len(chunks), 1.0))
    return len(chunks)


# =====================================================================
# RECHERCHE HYBRIDE (filtre + embeddings + mots-clés)
# =====================================================================
def expand_query(question):
    """Ajoute les équivalents anglais (pays, termes) à la question."""
    low = question.lower()
    extra, countries = [], []
    for fr, en in COUNTRIES.items():
        if re.search(rf"(?<!\w){re.escape(fr)}(?!\w)", low):
            if en not in countries:
                countries.append(en)
    for fr, en in FR_EN.items():
        if re.search(rf"(?<!\w){re.escape(fr)}(?!\w)", low):
            extra.append(en)
    for tok in re.findall(r"\b[A-Z]{2,5}\b", question):  # USA, UK, UAE...
        if tok not in countries and tok not in {"CSV", "PDF", "TXT", "DOCX", "XLSX"}:
            countries.append(tok)
    years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    expanded = question + " " + " ".join(extra + countries)
    return expanded, years, countries


def keyword_score(text, doc):
    tokens = re.findall(r"\w+", text.lower())
    tokens = {t for t in tokens if (len(t) >= 3 or t.isdigit()) and t not in STOPWORDS}
    low = doc.lower()
    return sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}\b", low))


def _group(values):
    conds = [{"$contains": v} for v in values]
    return conds[0] if len(conds) == 1 else {"$or": conds}


def retrieve(collection, question, search_hint, k):
    total = collection.count()
    expanded, years, countries = expand_query(search_hint)
    emb = embed([expanded])

    def run(where_document, n):
        kwargs = dict(
            query_embeddings=emb,
            n_results=min(n, total),
            include=["documents", "metadatas", "distances"],
        )
        if where_document:
            kwargs["where_document"] = where_document
        return collection.query(**kwargs)

    # Du filtre le plus strict (année + pays) au plus souple (aucun)
    attempts = []
    if years and countries:
        attempts.append({"$and": [_group(years), _group(countries)]})
    if years:
        attempts.append(_group(years))
    if countries:
        attempts.append(_group(countries))
    attempts.append(None)

    res = None
    for where_doc in attempts:
        try:
            r = run(where_doc, 100 if where_doc else 40)
        except Exception:
            continue
        if r["documents"] and r["documents"][0]:
            res = r
            break
    if res is None:
        return []

    rows = list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))
    rows.sort(key=lambda r: (-keyword_score(expanded, r[0]), r[2]))
    return rows[:k]


# =====================================================================
# OLLAMA
# =====================================================================
def list_ollama_models():
    try:
        import ollama
        data = ollama.list()
        models = data["models"] if isinstance(data, dict) else data.models
        names = []
        for m in models:
            name = m.get("model") or m.get("name") if isinstance(m, dict) else (
                getattr(m, "model", None) or getattr(m, "name", None)
            )
            if name:
                names.append(name)
        return names
    except Exception:
        return []


SYSTEM_PROMPT = (
    "Tu es un assistant qui répond uniquement à partir du CONTEXTE fourni. "
    "Si la réponse n'est pas dans le contexte, dis clairement que tu ne trouves pas "
    "l'information dans les documents. N'invente rien. "
    "Cite les valeurs exactes avec leur unité. "
    "Réponds dans la langue de la question."
)


def stream_answer(messages, model):
    import ollama
    for chunk in ollama.chat(
        model=model,
        messages=messages,
        stream=True,
        options={"num_ctx": 4096, "temperature": 0.1},
    ):
        yield chunk["message"]["content"]


# ---- INTERFACE ----
collection = get_collection()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Barre latérale ----------
with st.sidebar:
    st.header("⚙️ Paramètres")
    installed = list_ollama_models()
    if installed:
        default_idx = installed.index(DEFAULT_LLM) if DEFAULT_LLM in installed else 0
        model_name = st.selectbox("Modèle Ollama", installed, index=default_idx)
    else:
        model_name = st.text_input("Modèle Ollama", value=DEFAULT_LLM)
        st.caption("⚠️ Ollama ne répond pas ou aucun modèle n'est installé.")
    top_k = st.slider("Passages utilisés pour répondre", 3, 15, 8)

    st.header("📁 Documents indexés")
    total_passages = collection.count()
    metas_all = collection.get(include=["metadatas"])["metadatas"] if total_passages else []
    counts = Counter(m["source"] for m in metas_all)
    if counts:
        for src, n in counts.items():
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{src}**  \n{n} passages")
            if c2.button("🗑️", key=f"del_{src}", help=f"Supprimer {src}"):
                collection.delete(where={"source": src})
                st.rerun()
    else:
        st.caption("Aucun document indexé.")

    c1, c2 = st.columns(2)
    if c1.button("Vider la base"):
        get_client().delete_collection(COLLECTION_NAME)
        st.session_state.messages = []
        st.rerun()
    if c2.button("Effacer le chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Import ----------
files = st.file_uploader(
    "Importer tes documents",
    type=["pdf", "txt", "docx", "csv", "xlsx"],
    accept_multiple_files=True,
)

if st.button("Analyser les documents", type="primary"):
    if not files:
        st.warning("Importe au moins un fichier.")
    else:
        for file in files:
            try:
                st.write(f"Analyse de **{file.name}**...")
                bar = st.progress(0.0)
                n = index_file(collection, file.name, file.getvalue(), bar)
                st.success(f"{file.name} : {n} passages indexés")
            except Exception as e:
                st.error(f"Erreur avec {file.name} : {e}")
        st.info("✅ Terminé. Tu peux poser tes questions ci-dessous.")

# ---------- Conversation ----------
st.divider()
st.subheader("💬 Pose tes questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Pose une question sur tes documents...")

if question:
    previous_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    history = st.session_state.messages[-4:]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if collection.count() == 0:
            answer = "⚠️ Importe et analyse d'abord tes documents."
            st.warning(answer)
        else:
            # Question courte de suivi : on y ajoute la question précédente
            search_hint = question
            if len(question.split()) < 5 and previous_questions:
                search_hint = previous_questions[-1] + " " + question

            try:
                with st.spinner("Recherche dans les documents..."):
                    rows = retrieve(collection, question, search_hint, top_k)

                context = "\n\n".join(
                    f"[{m['source']}, {m['location']}]\n{d}" for d, m, _ in rows
                )
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                messages += [{"role": m["role"], "content": m["content"]} for m in history]
                messages.append(
                    {"role": "user", "content": f"CONTEXTE:\n{context}\n\nQUESTION:\n{question}"}
                )

                answer = st.write_stream(stream_answer(messages, model_name))

                sources = sorted({(m["source"], m["location"]) for _, m, _ in rows})
                with st.expander("📚 Sources consultées"):
                    for src, loc in sources:
                        st.write(f"- {src} ({loc})")
                    st.caption("Passages utilisés :")
                    for d, _, _ in rows:
                        st.code(d[:300], language=None)
            except Exception as e:
                answer = (
                    f"Erreur : {e}\n\nVérifie qu'Ollama est démarré et que le modèle est "
                    f"installé : `ollama pull {model_name}`"
                )
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
