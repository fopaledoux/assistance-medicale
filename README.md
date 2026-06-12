# Assistant Medical RAG avec LLMs

Application web d'assistant medical en francais basee sur une architecture RAG en ligne.
Le projet sera construit progressivement avec FastAPI, React, PostgreSQL,
LangChain LCEL, Wikipedia, Ollama, Chroma optionnel, MLflow 3 et Docker Compose.

> Phase actuelle : RAG principal Wikipedia/LCEL/Ollama, avec Chroma local disponible en option.

## Objectif de la Phase 1

- Creer l'arborescence complete du projet.
- Ajouter un backend FastAPI minimal.
- Ajouter un frontend React + Vite + TailwindCSS minimal.
- Ajouter Docker Compose avec backend, frontend et PostgreSQL.
- Ajouter `.env.example`, `Makefile` et une documentation initiale.
- Verifier que `GET /health` fonctionne.

## Objectif de la Phase 2

- Configurer SQLAlchemy avec PostgreSQL.
- Ajouter les modeles utilisateurs, documents et conversations.
- Ajouter une migration Alembic initiale.
- Implementer `POST /auth/register`, `POST /auth/login` et `GET /auth/me`.
- Proteger les routes sensibles avec un token JWT Bearer.

## Objectif de la Phase 3

- Implementer une abstraction `StorageService`.
- Stocker les fichiers localement dans `data/raw`, y compris les documents televerses par les administrateurs.
- Preparer un adaptateur `S3Storage` compatible MinIO sans l'activer par defaut.
- Calculer un hash SHA-256 pour eviter les doublons.
- Ajouter l'upload de document protege par JWT et reserve aux administrateurs.
- Stocker uniquement les metadonnees documentaires dans PostgreSQL.

## Objectif de la Phase 4

- Permettre le depot local de PDF, TXT, HTML, XML et Markdown dans `data/raw`.
- Extraire le texte des documents locaux.
- Nettoyer le texte extrait.
- Decouper le texte en chunks.
- Sauvegarder les chunks en JSONL dans `data/processed/chunks.jsonl`.
- Sauvegarder un manifest de metadonnees dans `data/processed/ingestion_manifest.jsonl`.
- Preparer les citations avec source, page PDF si disponible et index de chunk.

## Objectif de la Phase 5

- Ajouter Chroma en stockage persistant dans `data/chroma` via LangChain.
- Utiliser BioBERT comme modele d'embeddings biomedical par defaut.
- Indexer les chunks de `data/processed/chunks.jsonl` dans Chroma.
- Stocker les metadonnees utiles pour la recherche et les citations.
- Ajouter une recherche `top_k` avec seuil minimum de similarite.

## Objectif de la Phase 6

- Configurer Ollama comme serveur LLM local.
- Configurer `llama3.2:3b` comme modele principal.
- Ajouter un service LLM backend base sur LangChain/Ollama.
- Tester une generation simple.
- Retourner une erreur claire si Ollama n'est pas disponible.

## Objectif de la Phase 7

- Ajouter `POST /rag/ask`.
- Recevoir une question utilisateur.
- Rechercher les chunks pertinents dans Chroma via LangChain.
- Construire un prompt medical strict.
- Envoyer le prompt a Ollama/Llama 3.2 via LangChain si des sources pertinentes existent.
- Retourner reponse, sources et avertissement medical.
- Stocker la question et la reponse.
- Refuser de repondre si aucune source pertinente n'est trouvee.
- Repondre en francais.

## Objectif de la Phase 8

- Detecter les questions urgentes ou dangereuses.
- Ajouter des messages de prudence.
- Interdire les diagnostics definitifs.
- Interdire les prescriptions personnalisees.
- Ajouter un avertissement medical obligatoire.
- Ajouter un niveau de confiance : `élevé`, `moyen`, `faible`,
  `sources insuffisantes`.

## Objectif de la Phase 9

- Creer les pages login et register.
- Creer le layout principal applicatif.
- Creer une interface chatbot medical.
- Afficher reponse, sources, extraits, confiance et avertissement medical.
- Creer une page historique.
- Creer une page documents.
- Gerer les erreurs et les loaders.

## Objectif de la Phase 10

- Ajouter MLflow 3 dans Docker Compose.
- Logger chaque question RAG avec les parametres et metriques utiles.
- Ajouter `app/evaluation/mlflow_tracker.py`.
- Ajouter un feedback utilisateur utile/pas utile et note de 1 a 5.

## Objectif de la Phase 12

- Completer Docker Compose avec backend, frontend, PostgreSQL, Chroma
  persistant, MLflow et MinIO optionnel.
- Ajouter des volumes persistants pour la base, Chroma, les documents et
  MLflow.
- Fournir un `.env.example` complet.
- Verifier le lancement avec `docker compose up --build`.

## Architecture

```text
medical-rag-assistant/
|-- backend/
|   |-- app/
|   |   |-- main.py
|   |   |-- core/
|   |   |-- auth/
|   |   |-- users/
|   |   |-- documents/
|   |   |-- ingestion/
|   |   |-- storage/
|   |   |-- rag/
|   |   |-- chat/
|   |   |-- safety/
|   |   |-- evaluation/
|   |   `-- db/
|   |-- tests/
|   |-- alembic/
|   |-- alembic.ini
|   |-- requirements.txt
|   `-- Dockerfile
|-- frontend/
|   |-- src/
|   |-- package.json
|   `-- Dockerfile
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- chroma/
|   `-- chroma/
|-- docker-compose.yml
|-- .env.example
|-- README.md
`-- Makefile
```

## Lancement local avec Docker

Le fichier `.env.example` contient les variables utiles. Docker Compose peut
demarrer avec les valeurs par defaut, mais vous pouvez creer un `.env` local :

```bash
cp .env.example .env
```

Demarrer les services :

```bash
make dev
```

Si `make` n'est pas installe, utilisez directement Docker Compose :

```bash
docker compose up --build
```

Services exposes :

- Backend FastAPI : <http://localhost:8000>
- Documentation API : <http://localhost:8000/docs>
- Frontend Vite : <http://localhost:5173>
- MLflow : <http://localhost:5000>
- PostgreSQL : `localhost:5432`
- MinIO optionnel : API `localhost:9000`, console <http://localhost:9001>

Stockages persistants :

- `postgres_data` : donnees PostgreSQL.
- `./data/raw` monte dans `/app/data/raw` : documents sources et documents televerses par les administrateurs.
- `./data/processed` monte dans `/app/data/processed` : chunks et manifests.
- `./data/chroma` monte dans `/app/data/chroma` : index Chroma.
- `mlflow_data` : base SQLite et artefacts MLflow.
- `minio_data` : objets MinIO lorsque le profil `minio` est active.
- `ollama_data` : modeles Ollama persistants.
- `huggingface_cache` : cache persistant du modele BioBERT.

Verifier le backend :

```bash
curl http://localhost:8000/health
```

Reponse attendue :

```json
{
  "status": "ok",
  "service": "backend",
  "project": "Assistant Medical RAG avec LLMs",
  "version": "0.1.0"
}
```

## Commandes utiles

```bash
make dev      # Lance backend, frontend et postgres
make test     # Execute les tests backend
make logs     # Affiche les logs Docker Compose
make down     # Arrete les services
make migrate  # Applique les migrations Alembic
make ingest   # Ingestion locale des fichiers data/raw
make index    # Indexe les chunks dans Chroma
make llm-test # Teste une generation simple via Ollama/Llama 3.2
```

Equivalents Docker Compose sans `make` :

```bash
docker compose up --build
docker compose run --rm backend python -m pytest
docker compose logs -f
docker compose down
docker compose run --rm backend alembic upgrade head
docker compose run --rm backend python -m app.ingestion.pipeline
docker compose run --rm backend python -m app.rag.vectorstore index
docker compose run --rm backend python -m app.rag.llm "Reponds en une phrase: bonjour."
```

Activer MinIO si vous voulez tester le stockage S3 compatible :

```bash
docker compose --profile minio up -d minio
```

Puis configurez si besoin :

```env
STORAGE_BACKEND=s3
S3_ENDPOINT_URL=http://minio:9000
S3_ACCESS_KEY_ID=minioadmin
S3_SECRET_ACCESS_KEY=minioadmin
S3_BUCKET_NAME=medical-rag-documents
```

## Authentification

Endpoints disponibles :

- `POST /auth/register` : cree un utilisateur.
- `POST /auth/login` : retourne un token JWT Bearer.
- `GET /auth/me` : retourne l'utilisateur connecte.

Les routes `/documents` et `/chat/sessions` exigent un token Bearer.
L'upload documentaire est reserve aux administrateurs.

L'inscription utilisateur se fait depuis `/`. L'inscription administrateur se
fait directement depuis `/admin`.

## Documents

Endpoints disponibles :

- `POST /documents/upload` : upload admin uniquement en `multipart/form-data`
  avec un champ `file`.
- `POST /documents/upload/batch` : upload admin de plusieurs fichiers en
  `multipart/form-data` avec un champ `files` repete pour chaque fichier.
- `GET /documents` : liste les documents de l'utilisateur connecte.

Les fichiers sont stockes sur disque dans `data/raw` avec un chemin determine par leur hash,
par exemple `data/raw/f0/<sha256>_README.md`. PostgreSQL stocke uniquement
les metadonnees : proprietaire, nom, chemin de stockage, backend, hash, taille,
type MIME, statut et date de creation.

Si un meme utilisateur renvoie le meme contenu, l'API retourne le document
existant avec `created=false` au lieu de creer un doublon. L'interface admin
permet de selectionner plusieurs fichiers et les envoie en une seule requete
batch.

Apres un upload, le backend lance automatiquement la chaine documentaire si
`DOCUMENT_AUTO_PROCESSING_ENABLED=true` :

```text
upload -> data/raw -> metadata PostgreSQL -> pending_ingestion -> ingestion
-> extraction/nettoyage/chunking -> data/processed -> embeddings LangChain
-> Chroma via LangChain -> Ollama via LangChain -> reponse sourcee
-> indexed -> disponible dans le chatbot
```

Si l'ingestion ou l'indexation echoue, le document passe en
`ingestion_failed`.

Configuration stockage :

```env
STORAGE_BACKEND=local
STORAGE_LOCAL_ROOT=/app/data
RAW_DOCUMENTS_PATH=/app/data/raw
UPLOAD_DOCUMENTS_PATH=/app/data/raw
PROCESSED_DOCUMENTS_PATH=/app/data/processed
CHUNKS_PATH=/app/data/processed/chunks.jsonl
INGESTION_MANIFEST_PATH=/app/data/processed/ingestion_manifest.jsonl
CHROMA_DB_PATH=/app/data/chroma
DOCUMENT_AUTO_PROCESSING_ENABLED=true
S3_ENDPOINT_URL=http://minio:9000
S3_ACCESS_KEY_ID=minioadmin
S3_SECRET_ACCESS_KEY=minioadmin
S3_BUCKET_NAME=medical-rag-documents
S3_REGION_NAME=us-east-1
```

`S3Storage` est prepare pour MinIO, mais le flux MVP utilise `LocalStorage`.

## Ingestion locale

Deposez des fichiers `.pdf`, `.txt`, `.html`, `.htm`, `.xml` ou `.md` dans `data/raw`, puis
lancez :

```bash
make ingest
```

Sans `make` :

```bash
docker compose run --rm backend python -m app.ingestion.pipeline
```

Sorties generees :

- `data/processed/chunks.jsonl` : chunks prets pour le futur index vectoriel.
- `data/processed/ingestion_manifest.jsonl` : metadonnees par document source.

Chaque ligne de `chunks.jsonl` contient :

- `id` : identifiant stable base sur le hash du fichier et l'index du chunk.
- `text` : texte nettoye du chunk.
- `metadata` : fichier source, chemin, hash, taille, type MIME, page et offsets.
- `citation` : libelle, chemin source, page PDF si disponible et index du chunk.

Options utiles :

```bash
docker compose run --rm backend python -m app.ingestion.pipeline --chunk-size 1200 --chunk-overlap 200
```

## Chroma et recherche

Le moteur principal de l'application utilise Wikipedia en ligne. Chroma reste
disponible si vous voulez indexer des documents locaux et definir
`RAG_RETRIEVER_BACKEND=chroma`.

Les chunks generes par l'ingestion peuvent etre indexes dans une collection
Chroma persistante via `langchain-chroma` :

```bash
make index
```

Sans `make` :

```bash
docker compose run --rm backend python -m app.rag.vectorstore index
```

Le stockage Chroma est conserve dans `/app/data/chroma`, monte depuis
`./data/chroma`. Le modele d'embeddings par defaut pour Chroma est le fallback
local, afin que le backend Wikipedia/Ollama reste leger et ne telecharge pas
Torch au build Docker :

```env
EMBEDDING_MODEL_NAME=hashing-mvp-384
EMBEDDING_DIMENSIONS=384
```

BioBERT reste possible pour un RAG documentaire local plus semantique, mais il
est optionnel car il installe `sentence-transformers` et Torch :

```bash
pip install -r backend/requirements-biobert.txt
```

Puis configurez :

```env
EMBEDDING_MODEL_NAME=biobert
EMBEDDING_DIMENSIONS=768
```

Apres un changement de modele d'embeddings ou de dimensions, supprimez ou
reinitialisez l'index Chroma puis relancez l'indexation. Les vecteurs BioBERT
ne sont pas compatibles avec les anciens vecteurs `hashing-mvp-384`.

Metadonnees indexees :

- `document_id`
- `chunk_id`
- `title`
- `source`
- `source_url`
- `page`
- `section`
- `document_type`

Recherche CLI :

```bash
docker compose run --rm backend python -m app.rag.vectorstore search "question medicale" --top-k 5 --min-similarity 0.2
```

Recherche Python :

```python
from app.rag.retriever import search_top_k

results = search_top_k("question medicale", top_k=5, min_similarity=0.2)
```

Configuration :

```env
CHROMA_PERSIST_DIR=/app/data/chroma
CHROMA_COLLECTION_NAME=medical_rag_chunks
EMBEDDING_MODEL_NAME=hashing-mvp-384
EMBEDDING_DIMENSIONS=384
BIOBERT_MODEL_NAME=pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb
BIOBERT_DEVICE=cpu
BIOBERT_BATCH_SIZE=16
BIOBERT_NORMALIZE_EMBEDDINGS=true
HF_HOME=/app/models/huggingface
RAG_MIN_SIMILARITY=0.2
RAG_RETRIEVER_BACKEND=wikipedia
WIKIPEDIA_LANG=fr
WIKIPEDIA_TOP_K_RESULTS=3
WIKIPEDIA_MAX_CHARS_PER_DOC=2500
WIKIPEDIA_MEDICAL_ONLY=true
WIKIPEDIA_MEDICAL_SEARCH_MULTIPLIER=4
GOOGLE_SCHOLAR_ENABLED=true
GOOGLE_SCHOLAR_SERPAPI_KEY=
GOOGLE_SCHOLAR_TOP_K_RESULTS=2
GOOGLE_SCHOLAR_LANG=fr
GOOGLE_SCHOLAR_TIMEOUT_SECONDS=15
GOOGLE_SCHOLAR_MEDICAL_ONLY=true
```

## Ollama et Llama 3.2

Le modele principal configure pour le MVP est `llama3.2:3b`. Le backend
l'appelle avec `ChatOllama` depuis `langchain-ollama`.

Option 1 : Ollama local sur la machine hote.

```bash
ollama pull llama3.2:3b
ollama serve
```

Pour appeler Ollama depuis le backend Docker avec Ollama installe sur l'hote,
definissez :

```env
OLLAMA_BASE_URL_DOCKER=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.2:3b
```

Option 2 : service Ollama Docker.

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull llama3.2:3b
```

Dans ce cas, laissez :

```env
OLLAMA_BASE_URL_DOCKER=http://ollama:11434
OLLAMA_MODEL=llama3.2:3b
```

Tester une generation :

```bash
docker compose run --rm backend python -m app.rag.llm "Reponds en une phrase: bonjour."
```

Si Ollama n'est pas joignable ou si le modele n'est pas disponible, la commande
retourne une erreur JSON explicite au lieu d'une trace Python brute.

Docker Compose inclut aussi le service `ollama-models`, qui execute
`ollama pull ${OLLAMA_MODEL:-llama3.2:3b}` avant le demarrage effectif du
backend.

Configuration LLM :

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_BASE_URL_DOCKER=http://ollama:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_TIMEOUT_SECONDS=600
OLLAMA_KEEP_ALIVE=30m
OLLAMA_TEMPERATURE=0.2
OLLAMA_NUM_PREDICT=512
```

## Pipeline RAG

Par defaut, `/rag/ask` interroge Wikipedia en francais via
`langchain_community.retrievers.WikipediaRetriever`, filtre les resultats pour
ne conserver que des articles a signal medical explicite, construit un prompt
avec `ChatPromptTemplate`, puis execute une chaine LCEL avec `OllamaLLM`. Le
backend conserve les garde-fous medicaux, l'historique de chat, les citations,
le feedback et le logging MLflow.

Si `GOOGLE_SCHOLAR_SERPAPI_KEY` est renseignee, le pipeline ajoute aussi des
publications Google Scholar via SerpAPI au contexte RAG. Cette source enrichit
Wikipedia ou Chroma sans les remplacer; si la cle est absente ou si l'API est
indisponible, le backend continue avec les sources principales.

Pour revenir au RAG local Chroma :

```env
RAG_RETRIEVER_BACKEND=chroma
```

Endpoint protege :

```http
POST /rag/ask
Authorization: Bearer <token>
Content-Type: application/json
```

Payload :

```json
{
  "question": "Quels sont les conseils disponibles ?",
  "top_k": 5,
  "min_similarity": 0.2,
  "session_id": null
}
```

Reponse :

```json
{
  "answer": "Reponse en francais avec avertissement medical.",
  "sources": [
    {
      "document_id": "...",
      "chunk_id": "...",
      "title": "...",
      "source": "raw/document.txt",
      "source_url": null,
      "page": null,
      "section": null,
      "document_type": "txt",
      "score": 0.82,
      "citation_label": "document.txt, chunk 1",
      "text": "Extrait source utilise."
    }
  ],
  "warning": "Cette reponse est une aide informationnelle et ne remplace pas un avis medical professionnel.",
  "cautions": [
    "Les informations fournies doivent etre interpretees avec prudence et dans leur contexte clinique."
  ],
  "confidence": "moyen",
  "safety_flags": [],
  "refused": false,
  "session_id": 1,
  "question_message_id": 1,
  "answer_message_id": 2
}
```

Si aucune source ne depasse le seuil de similarite, le backend ne contacte pas
Ollama et retourne `refused=true` avec une explication. La question et la
reponse sont tout de meme stockees dans l'historique de chat.

## MLflow et feedback

MLflow 3 est expose sur <http://localhost:5000>. Le backend logge chaque question
RAG dans l'experiment `medical-rag` lorsque `MLFLOW_TRACKING_ENABLED=true`.
Le client Python backend et le serveur MLflow sont alignes sur la meme version
majeure pour eviter les incompatibilites 2.x/3.x.

Dans l'interface MLflow 3.13.0, les questions RAG sont visibles a deux
endroits :

- `Experiments` -> `medical-rag` : runs `rag_question` avec parametres,
  metriques, tags et artefacts.
- `Traces` : trace `rag_question` avec apercu de la question, apercu de la
  reponse, utilisateur, session, sources, confiance et flags de securite.

Parametres et metriques logges :

- `model_name`
- `retriever_backend`
- `top_k`
- `chunk_size`
- `similarity_threshold`
- `response_time`
- `number_of_sources`
- `confidence_score`

Tags utiles :

- `app`
- `feature`
- `confidence`
- `refused`
- `retriever_backend`
- `question_preview`
- `answer_preview`
- `tracking_backend`
- `mlflow_major_version`
- `mlflow_client_version`

Artefacts crees par run :

- `rag/request_response.json` : payload complet question, reponse, sources,
  garde-fous et metadonnees.
- `rag/answer.md` : rendu Markdown lisible dans l'UI.

Configuration :

```env
MLFLOW_TRACKING_ENABLED=true
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=medical-rag
MLFLOW_VERSION=v3.13.0
MLFLOW_BACKEND_STORE_URI=sqlite:////mlflow/mlflow.db
MLFLOW_ARTIFACT_ROOT=/mlflow/artifacts
MLFLOW_ALLOWED_HOSTS=localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,mlflow,mlflow:5000,medical_rag_mlflow,medical_rag_mlflow:5000
```

MLflow 3 active une validation de l'en-tete `Host`. La variable
`MLFLOW_ALLOWED_HOSTS` autorise donc a la fois l'acces local depuis le
navigateur et l'appel interne Docker du backend vers `http://mlflow:5000`.

Endpoint feedback protege :

```http
POST /rag/feedback
Authorization: Bearer <token>
Content-Type: application/json
```

Payload :

```json
{
  "answer_message_id": 2,
  "useful": true,
  "rating": 5
}
```

Le feedback est associe a la reponse de l'utilisateur connecte et peut etre
mis a jour en renvoyant un nouveau feedback pour le meme `answer_message_id`.

## Interface frontend

Le frontend Vite expose deux entrees authentifiees :

- `/` : cote utilisateur, connexion et inscription des utilisateurs standards.
- `/admin` : cote administrateur, connexion et inscription des admins.
- `Chat medical` : envoi de question a `POST /rag/ask`, affichage de la
  reponse, sources, extraits, confiance, feedback, flags de securite et
  avertissement.
- `Historique` : lecture de `GET /chat/sessions`.
- `Documents` : upload visible seulement pour les administrateurs et liste via
  `GET /documents`.

Le chemin `/admin` refuse l'acces si `/auth/me` indique `is_superuser=false`.
Un administrateur peut aussi ouvrir `/` et utiliser l'application comme un
utilisateur standard.

Le frontend utilise `VITE_API_BASE_URL` si fourni, sinon
`http://localhost:8000`.

### Garde-fous medicaux

Le pipeline detecte notamment :

- situations urgentes : douleur thoracique, essoufflement, AVC, convulsions,
  hemorragie, overdose, idees suicidaires, etc.
- demandes dangereuses : modification de traitement, dose personnalisee,
  melange de medicaments, ordonnance.
- demandes de diagnostic definitif.
- demandes de prescription personnalisee.

Le backend ajoute alors des messages de prudence dans `cautions`, renseigne
`safety_flags`, et renforce la reponse finale. Les diagnostics definitifs et
prescriptions personnalisees sont explicitement refuses.

Niveaux de confiance :

- `élevé` : plusieurs sources avec score eleve.
- `moyen` : source pertinente avec score correct.
- `faible` : source trouvee mais score limite.
- `sources insuffisantes` : aucune source pertinente.

## Stockage documentaire

Les fichiers lourds ne seront pas stockes dans PostgreSQL.

- `data/raw/` : documents sources locaux et documents uploades par les administrateurs.
- `data/processed/` : textes nettoyes JSON/JSONL.
- `data/chroma/` : stockage persistant Chroma.

PostgreSQL stockera uniquement les metadonnees, chemins, utilisateurs,
historiques, reponses et references.

## Prochaines phases

Les prochaines phases pourront ajouter des tableaux de suivi qualite, des
rapports comparatifs et une configuration de production plus stricte.
