# Agent and maintainer guide

This file contains the detailed implementation reference for coding agents and
maintainers. Keep the root `README.md` concise and user-oriented. When behavior,
configuration, artifact schemas, or report generation changes, update this file
with the technical details and update `README.md` only when the user workflow or
public methodology changes.

## Licensing and distribution

Original project code and documentation use the MIT License in `LICENSE`.
Third-party exceptions are documented in `THIRD_PARTY_NOTICES.md`; bundled
Poppins fonts retain `src/bench/report_fonts/OFL.txt` under OFL-1.1.
Package metadata uses `MIT AND OFL-1.1` because distributions contain both
project code and fonts. The build requires setuptools 77.0.3 or newer for
SPDX license expressions and `project.license-files`, which includes the MIT
license, third-party notices, and font license in distributions.
Dependencies, engine images, datasets, and models retain their upstream terms.

## Detailed benchmark reference

This CLI benchmarks retrieval quality and performance on IR datasets across:
- Manticore full-text
- Manticore vector
- Manticore hybrid
- Qdrant full-text-like sparse retrieval (BM25 in Qdrant sparse vectors)
- Qdrant dense vector retrieval (vectors sourced from the shared cache)
- Qdrant hybrid search (native Query API prefetch + weighted reciprocal-rank fusion)
- Meilisearch lexical search
- Meilisearch vector search (user-provided vectors from the shared cache)
- Meilisearch hybrid search (query text + cached query vector)
- OpenSearch lexical search
- OpenSearch vector search (user-provided vectors from the shared cache)
- OpenSearch hybrid search (native `hybrid` query + search-pipeline weighted RRF)
- Elasticsearch lexical search
- Elasticsearch vector search (user-provided vectors from the shared cache)
- Elasticsearch hybrid search (query text + cached query vector)
- Typesense lexical search
- Typesense vector search (user-provided vectors from the shared cache)
- Typesense hybrid search (query text + cached query vector)
- Milvus native BM25 search over concatenated text fields
- Milvus dense vector search (user-provided vectors from the shared cache)
- Milvus hybrid search (native reciprocal-rank fusion of BM25 and dense rankings)
- MariaDB full-text search (`MATCH ... AGAINST`)
- MariaDB vector search (`VECTOR INDEX` + `VEC_DISTANCE`)
- MariaDB hybrid search (one server-side CTE query with weighted reciprocal-rank fusion of full-text and vector rankings)
- SereneDB full-text search (inverted index + BM25)
- SereneDB vector search (HNSW index over cached user-provided vectors in bundled profiles)
- SereneDB hybrid search (one server-side SQL statement with weighted reciprocal-rank fusion of BM25 and HNSW vector rankings in bundled profiles)
- Weaviate lexical search
- Weaviate vector search (user-provided vectors from the shared cache)
- Weaviate hybrid search (query text + cached query vector)
- Vespa lexical search
- Vespa vector search (user-provided vectors from the shared cache)
- Vespa hybrid search (query text + cached query vector)

It produces reproducible artifacts (`metrics.json`, `per_query.csv`, `summary.md`, diagnostics) per run.

## Dataset

- Default source: `beir/trec-covid` via `ir_datasets`.
- Additional ready examples: `beir/nfcorpus/test`, `beir/scifact/test`, `beir/arguana`, `beir/scidocs`, `beir/fiqa/test`, `beir/cqadupstack/webmasters`, `msmarco-passage/dev/small`, `msmarco-passage/trec-dl-2019/judged`, `msmarco-passage/trec-dl-2020/judged`, `dl-typo`, `wands`, `hf-beir:theatticusproject/acord:test`.
- Dataset catalogs/docs:
  - [ir-datasets.com](https://ir-datasets.com/)
  - [WANDS on GitHub](https://github.com/wayfair/WANDS)
  - [ACORD on Hugging Face](https://huggingface.co/datasets/theatticusproject/acord)
- Corpus: COVID-19 research documents with `title` and `abstract` fields.
- Queries: official TREC-COVID topics.
  - Every topic has three official text fields: `query` (short keyword query),
    `question` (natural-language question), and `narrative` (long description).
  - One physical source, prepared directory, corpus, qrels set, embedding cache,
    and engine index are shared by three logical benchmark datasets:
    - `trec-covid-query` -> `query`
    - `trec-covid-question` -> `question`
    - `trec-covid-narrative` -> `narrative`
  - The run matrix expands every TREC-COVID engine/profile/mode row into these
    three logical datasets. Within a run, full-text, vector, and both branches
    of hybrid retrieval all receive the selected logical dataset's same text.
  - Every new run records the physical `dataset_source`, logical
    `benchmark_dataset_id`, `dataset_family: trec-covid`, and `query_field`.
    The three logical datasets are distinct report cohorts. Global aggregates
    average them within the TREC-COVID family before averaging across dataset
    families, so TREC-COVID does not receive triple weight.
  - Legacy TREC-COVID artifacts without the new identity metadata are mapped as
    requested: full-text -> `trec-covid-query`; vector/hybrid ->
    `trec-covid-narrative`. There are no legacy `question` results.
  - Prepared TREC-COVID topic fields are explicit: `query`, `question`, and
    `narrative`. Prepared schema v1 files must be regenerated before the
    `question` view can run.
  - Direct TREC-COVID `run --mode both` calls must pass
    `--benchmark-dataset`; the interactive run matrix always supplies it.
  - Example topics from TREC-COVID:
    - Topic `1`
      - query: `coronavirus origin`
      - question: `what is the origin of COVID-19`
      - narrative: `seeking range of information about the SARS-CoV-2 virus's origin, including its evolution, animal source, and first transmission into humans`
    - Topic `2`
      - query: `coronavirus response to weather changes`
      - question: `how does the coronavirus respond to changes in the weather`
      - narrative: `seeking range of information about the SARS-CoV-2 virus viability in different weather/climate conditions as well as information related to transmission of the virus in different climate conditions`
- Judgments: official TREC-COVID qrels (query-document relevance labels) used for quality metrics.
  - Labels are graded relevance values from the dataset qrels.
  - Metric interpretation in this benchmark:
    - `ndcg@k`: uses graded relevance values directly.
    - `map@k` and `recall@k`: treat documents with relevance `> 0` as relevant.
  - Qrels are filtered to the prepared document set.

Prepared outputs (source-scoped):
- `data/prepared/<source-slug>/docs.jsonl`
- `data/prepared/<source-slug>/topics.jsonl`
- `data/prepared/<source-slug>/qrels.tsv`

Examples:
- `beir/trec-covid` -> `data/prepared/beir-trec-covid/`
- `beir/nfcorpus/test` -> `data/prepared/beir-nfcorpus-test/`
- `beir/scifact/test` -> `data/prepared/beir-scifact-test/`
- `beir/arguana` -> `data/prepared/beir-arguana/`
- `beir/scidocs` -> `data/prepared/beir-scidocs/`
- `beir/fiqa/test` -> `data/prepared/beir-fiqa-test/`
- `beir/cqadupstack/webmasters` -> `data/prepared/beir-cqadupstack-webmasters/`
- `msmarco-passage/dev/small` -> `data/prepared/msmarco-passage-dev-small/`
- `dl-typo` -> `data/prepared/dl-typo/`
- `wands` -> `data/prepared/wands/`
- `hf-beir:theatticusproject/acord:test` -> `data/prepared/hf-beir-theatticusproject-acord-test/`

Recommended smaller BEIR datasets for faster iteration:
- `beir/scifact/test`
- `beir/arguana`
- `beir/scidocs`
- `beir/fiqa/test`
- `beir/cqadupstack/webmasters`

WANDS:
- source id: `wands`
- upstream: [Wayfair/WANDS](https://github.com/wayfair/WANDS)
- corpus: `42,994` products
- queries: `480`
- qrels: `233,448`
- labels are mapped as graded relevance: `Exact=2`, `Partial=1`, `Irrelevant=0`

DL-Typo:
- source id: `dl-typo`
- uses the public typo queries and qrels from `ielab/CharacterBERT-DR`
- reuses the standard MS MARCO Passage corpus on the document side
- prepared topics store the typo query for benchmarking and also keep the corrected query as `query_clean` for reference

Hugging Face BEIR-style sources:
- format: `hf-beir:<repo_id>:<split>`
- current example in this repo: `hf-beir:theatticusproject/acord:test`
- the loader expects a BEIR-style zip containing `corpus.jsonl`, `queries.jsonl`, and `qrels/<split>.tsv`

Note:
- Legacy prepared topic formats are no longer supported. If you have old prepared files, rerun `bench prepare`.

### MSMARCO Profiles

Recommended MSMARCO passage profiles in this repo:
- default benchmark: `msmarco-passage/dev/small`
- practical cheaper variant: `msmarco_lite_*` entries (`max_docs: 250000`, deterministic subset)
- secondary validation: `msmarco-passage/trec-dl-2019/judged`, `msmarco-passage/trec-dl-2020/judged`

Why this split:
- `dev/small` gives a practical judged query set for day-to-day tuning.
- TREC-DL judged sets provide higher-quality secondary validation on a small query set.

Runtime note:
- all of these still use the full MSMARCO passage corpus (~8.84M passages), so indexing/embedding remains heavy.
- `msmarco_lite_*` entries reduce this by limiting prepared docs (`dataset.max_docs`) while still keeping judged docs (`dataset.keep_qrels_docs: true`).

Example commands:
```bash
bench --config config.yaml prepare
bench --config config.yaml run --engine manticore --mode both --entry msmarco_passage_manticore
bench --config config.yaml run --engine manticore --mode both --entry msmarco_lite_manticore
bench --config config.yaml run --engine manticore --mode both --entry msmarco_trecdl_2019_manticore
bench --config config.yaml run --engine manticore --mode both --entry msmarco_trecdl_2020_manticore
```

### ACORD Profiles

Ready ACORD entries in this repo:
- `acord_manticore_ft`: Manticore full-text with lemmatization and `OR` query mode
- `acord_manticore_1bit`: Manticore vector with 1-bit quantization
- `acord_qdrant_ft`: Qdrant BM25
- `acord_qdrant_bq`: Qdrant dense with binary quantization

Prepared ACORD test split observed in this repo:
- docs: `3,931`
- queries: `57`
- qrels: `61,988`

## How It Works and Usage

Run `bench`, then choose the action in the interactive menu.

```bash
bench
```

Main actions:
1. `engines`: start/stop Docker-backed engines and watch their status/load live.
2. `prepare`: choose one or more dataset sources and download/prepare corpus/topics/qrels.
3. `index`: build search indexes/tables for selected engine+mode (opens interactive index matrix when selected from `bench`; prints live indexing progress with `processed/total`, percent, inserted rows, retries/failures, elapsed seconds; after each task, prints a completion summary whose `total_elapsed` covers ingestion plus any engine-side synchronization/finalization and whose average rate uses that total).
4. `run`: execute topic queries with fixed benchmark settings and compute metrics (opens interactive run matrix; variants come from named config profiles and include `PROFILE`, `ENGINE`, `MODE`, `MODEL/OPTS`).
5. `report`: render combined Markdown and standalone interactive HTML reports from selected artifacts.

Interactive menu controls: `↑/↓`, `ENTER`, `ESC/q` (and `SPACE` where multi-select is available). `ESC/q` returns from a submenu to the main menu and exits only from the main menu.

When launched from the main `bench` TUI, prepare, index, and benchmark-run tasks
mark themselves as started immediately before their long-running backend work.
Once the command returns, the dispatcher emits one terminal bell before drawing
the main menu again. Canceling before work starts does not ring, and explicitly
invoked subcommands remain one-shot and do not emit the main-menu bell.

The live engine window uses timed curses reads for periodic refreshes. Blocking
menus and table filter prompts explicitly restore blocking reads because curses
can retain the engine window's timeout across successive `wrapper()` calls in
the same `bench` process.

Note:

The index selector combines options discovered from all local `config*.yaml`
files (excluding templates). It keeps full-text and vector-capable build actions
separate even when they write to the same physical target. A full-text-only build
therefore remains available for engines or datasets whose vector index is too
expensive. Vector and hybrid profiles that share one vector-capable build are
still deduplicated into one row. When the full-text and vector-capable builds
write to the same combined physical target, that row is labeled `hybrid`, since
it builds both representations. Selecting either the `full-text` or `hybrid`
row in the TUI deselects the other shared-target action. For combined Manticore
and Qdrant targets, the hybrid row executes the required hybrid indexing mode.

When Manticore `fulltext_table`/`vector_table` or Qdrant
`bm25_collection`/`dense_collection` resolve to the same existing target, a
full-text-only build would drop the target and recreate it without the dense
vector field. Manticore interactive indexing requires an explicit `yes`.
Qdrant interactive indexing offers `yes`, `skip`, or `cancel`, so a selected
full-text-only action can be omitted while other builds continue. Non-interactive
indexing refuses either destructive rebuild unless `--yes` is supplied. Use the
hybrid build to recreate and retain the combined schema, or configure distinct
target names for isolated full-text/vector indexes; Qdrant native hybrid is not
available with separate collections. The indexing backend applies the same guard by default;
programmatic callers must opt in with
`allow_shared_manticore_fulltext_recreate=True` or
`allow_shared_qdrant_fulltext_recreate=True` after handling confirmation.

`prepare` also supports direct filtering:
- `bench --config config.yaml prepare --source msmarco-passage/dev/small`
- `bench --config config.yaml prepare --entry msmarco_lite_manticore`

## Installation

Requirement: Python `3.11+`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Steps:
1. `python3 -m venv .venv` creates an isolated Python 3 environment in `.venv` for this project.
2. `source .venv/bin/activate` activates that environment so `python`/`pip` point to project-local tools.
3. `pip install -e '.[dev]'` installs this project in editable mode plus dev dependencies (for example `pytest`), so code changes are picked up immediately without reinstall.

Notes:
- On some systems `python` points to Python 2; use `python3`.
- In `zsh`, quote `'.[dev]'` to avoid shell glob expansion.

Unit tests:
```bash
./.venv/bin/pytest -q tests/unit
```
They validate core benchmark logic (for example metric calculations and run/report matrix behavior) without requiring live engine services.

## Configuration

Config included in the repo:
- `config.yaml`: single source of truth.

`config.yaml.template` is kept as a documented reference with inline comments for all options.

### Embedding API Credentials
- in `config.yaml` under `embedding`:
  - `provider: "openai"` or `provider: "openrouter"`
  - `api_key: "..."` (inline), or
  - `api_key_file: "/absolute/path/to/keyfile"` (recommended)
  - `model: "..."` for the embedding model used by `bench prepare` and query embedding fallback

Example:
```yaml
embedding:
  provider: "openrouter"
  model: "qwen/qwen3-embedding-8b"
  api_key_file: "/Users/you/openrouter_key.txt"
```

### Manticore Full-Text Ranking Config
- `manticore.table_profile`: Manticore `CREATE TABLE` profile appended as `profile='<value>'`.
  - default: `relevance`
  - with Manticore `dev`, `profile='relevance'` expands to the recommended relevance settings, including stemming, field lengths, exact words, OR boolean mode, and the BM25A ranker with `avgdl=256`.
- `manticore.fulltext_options`: extra raw Manticore RT table options appended after `table_profile`.
  - default: empty
  - example: `stopwords='en'`
- `manticore.search_options`: raw Manticore search options list (including ranker settings).
  - default: empty; leave it empty to use the table profile ranker
  - examples: `ranker=bm25`, `ranker=proximity_bm25`, `ranker=bm25, fuzzy=1`
  - applies to both full-text and vector query paths
- `manticore.fulltext_query_mode`: how full-text query terms are combined before sending them to `MATCH()`.
  - `and`: explicit term conjunction
  - `or` (default): natural disjunction / broader recall
  - `quorum`: uses Manticore quorum syntax like `"term1 term2 term3"/0.5`
- `manticore.fulltext_query_quorum`: quorum threshold used when `fulltext_query_mode: "quorum"` (default: `0.5`)
- `manticore.fulltext_query_variant`: legacy/non-TREC compatibility setting for
  prepared `query_short`/`query_long` topics. TREC-COVID logical datasets ignore
  it and use their explicit `query_field` in every search mode.

### Manticore Vector Quantization/Search Config
- `manticore.vector_quantization`: `""` (off), `8bit`, `1bit`, or `1bitsimple`
- `manticore.vector_search_oversampling`: KNN query oversampling factor
- `manticore.vector_search_rescore`: `1`/`0` to enable/disable rescoring

### Qdrant Index, Hybrid, and Dense Search Config
- `qdrant.index_layout`: `combined` makes the index selector represent the shared dense+sparse build as a hybrid indexing action
- `qdrant.bm25_collection` / `qdrant.dense_collection`: use the same name for native hybrid search
- `qdrant.hybrid_rrf_k`: native Qdrant RRF constant; bundled value `61` preserves the former client RRF denominators (`60 + one-based rank`)
- `qdrant.hybrid_sparse_weight` / `qdrant.hybrid_dense_weight`: weights passed to native Qdrant RRF in sparse/dense prefetch order
- `qdrant.hybrid_candidates`: candidate limit for each native hybrid prefetch branch
- `qdrant.dense_binary_quantization`: enable binary quantization for dense collection
- `qdrant.dense_binary_always_ram`: keep quantized vectors in RAM
- `qdrant.dense_binary_query_encoding`: `default|binary|scalar4bits|scalar8bits`
- `qdrant.dense_search_quantization_rescore`: query-time rescore for quantized search
- `qdrant.dense_search_quantization_oversampling`: query-time oversampling
- `qdrant.dense_search_quantization_ignore`: bypass quantized vectors and use full-precision vectors

### Meilisearch Config
- `meilisearch.host`: server URL (default: `http://127.0.0.1:7700`)
- `meilisearch.api_key` / `meilisearch.api_key_file`: optional Meilisearch API key
- `meilisearch.index_name`: combined index name used for full-text, vector, and hybrid search
- `meilisearch.searchable_attributes`: fields searched by lexical and hybrid search
- `meilisearch.ranking_rules`: lexical ranking rules used by Meilisearch
- `meilisearch.stop_words`: optional stop word list
- `meilisearch.synonyms`: optional synonym map
- `meilisearch.typo_tolerance`: enable/disable typo tolerance
- `meilisearch.embedder_name`: name of the user-provided embedder configured on the vector index
- `meilisearch.vector_index`: suffix for the vector index name
- `meilisearch.hybrid_semantic_ratio`: hybrid search blend between lexical and semantic search
- `meilisearch.binary_quantized`: enable Meilisearch 1-bit vector storage for the configured embedder

### OpenSearch Config
- `opensearch.url`: server URL (default: `http://127.0.0.1:9200`)
- `opensearch.username` / `opensearch.password`: optional basic auth
- `opensearch.api_key` / `opensearch.api_key_file`: optional API key
- `opensearch.index_name`: combined index name used for full-text, vector, and hybrid search
- `opensearch.text_fields`: text fields used by lexical and hybrid search
- `opensearch.vector_field`: vector field name used for kNN search
- `opensearch.space_type`: OpenSearch kNN similarity (`cosinesimil`, etc.)
- `opensearch.hybrid_text_boost` / `hybrid_vector_boost`: relative lexical and
  vector weights for native RRF. The backend normalizes them to the `[0, 1]`
  values summing to `1` required by OpenSearch. The legacy option names remain
  for config compatibility.
- `opensearch.hybrid_rrf_k`: native RRF rank constant
- `opensearch.hybrid_candidates`: per-branch candidate depth used as the
  hybrid query's `pagination_depth` and dense kNN `k`

### Elasticsearch Config
- `elasticsearch.url`: server URL (default: `http://127.0.0.1:9201`)
- `elasticsearch.username` / `elasticsearch.password`: optional basic auth
- `elasticsearch.api_key` / `elasticsearch.api_key_file`: optional API key
- `elasticsearch.index_name`: combined index name used for full-text, vector, and hybrid search
- `elasticsearch.text_fields`: text fields used by lexical and hybrid search
- `elasticsearch.vector_field`: vector field name used for kNN search
- `elasticsearch.similarity`: `dense_vector` similarity (`cosine`, etc.)
- `elasticsearch.hybrid_text_boost`: lexical clause boost in hybrid search
- `elasticsearch.hybrid_vector_boost`: vector clause boost in hybrid search

### Typesense Config
- `typesense.url`: server URL (default: `http://127.0.0.1:8108`)
- `typesense.api_key` / `typesense.api_key_file`: Typesense API key
- `typesense.collection_name`: combined collection name used for full-text, vector, and hybrid search
- `typesense.text_fields`: text fields used by lexical and hybrid search
- `typesense.vector_field`: vector field name in the collection schema
- `typesense.vector_distance`: vector distance metric for the collection schema
- `typesense.hybrid_alpha`: hybrid blend parameter passed to `vector_query`

### Milvus Config

- `milvus.uri` / `milvus.database`: Milvus endpoint and database (defaults: `http://127.0.0.1:19530`, `default`)
- `milvus.token` / `milvus.token_file`: optional authentication token
- `milvus.collection_name`: combined collection used for BM25, vector, and hybrid search
- `milvus.text_fields`: source fields concatenated into the analyzed, unbounded `TEXT` configured by `content_field`
- `milvus.doc_id_max_length`: UTF-8 byte limit enforced on document IDs before insert
- `milvus.dense_vector_field`, `dense_index_type`, and `dense_metric_type`: dense-vector schema and index settings
- `milvus.sparse_vector_field`, `sparse_index_algorithm`, `bm25_k1`, and `bm25_b`: native BM25 function/index settings
- `milvus.hybrid_rrf_k` / `milvus.hybrid_candidates`: native RRF ranker and per-branch candidate count

### MariaDB Config

- `mariadb.host`, `port`, `user`, `password`, and `database`: MariaDB connection settings (defaults: `127.0.0.1:3307`, `bench`, `bench`, `search_quality_benchmark`)
- `mariadb.table_name`: combined InnoDB table used for all three search modes
- `mariadb.text_fields` / `fulltext_search_mode`: fields and `MATCH ... AGAINST` mode used by lexical retrieval
- `mariadb.vector_field`, `vector_distance`, and `vector_m`: vector column and HNSW index settings
- `mariadb.hybrid_alpha`: vector-branch weight; the text branch receives `1 - alpha`
- `mariadb.hybrid_rrf_k`: weighted reciprocal-rank-fusion constant
- `mariadb.hybrid_candidates`: top-N depth independently selected by the text and vector branches before fusion
- MariaDB hybrid retrieval follows the [documented server-side RRF pattern](https://mariadb.com/docs/server/reference/sql-structure/vectors/optimizing-hybrid-search-query-with-reciprocal-rank-fusion-rrf): one SQL statement uses CTEs for both candidate lists, `RANK()` window functions for branch ranks, and a `UNION ALL` full-outer-join equivalent for the final weighted score. MariaDB has no dedicated RRF operator; in report terminology this is native/server-side because Python does not retrieve or fuse two result sets.

### SereneDB Config

- `serenedb.host`, `port`, `user`, `password`, and `database`: PostgreSQL-wire connection settings (defaults: `127.0.0.1:7890`, `postgres`, `bench`, `postgres`)
- `serenedb.table_name`: combined table and inverted-index relation used for all three search modes
- `serenedb.text_fields`: fields tokenized by the English text-search dictionary and scored with BM25
- `serenedb.fulltext_min_match_ratio`: fraction of whitespace-delimited query terms that must match in each text field; the client passes all terms through `has_any_tokens` and derives SereneDB's integer `min_match` with `ceil(term_count × ratio)`. Bundled profiles use `0.1`.
- `serenedb.vector_field`: fixed-size `FLOAT[N]` column populated from the shared vector cache
- `serenedb.vector_metric`: `cosine`, `l2`, `l1`, or `ip`
- `serenedb.vector_index_type`: `ivf` or `hnsw`; bundled profiles use HNSW, like Manticore
- `serenedb.vector_quantization`: optional SereneDB vector quantizer; bundled profiles use `sq8`
- `serenedb.vector_query_mode`: `exact` reads the base table for an exact scan; `index` reads the inverted-index relation and uses its ANN implementation. Bundled profiles use `index`.
- `serenedb.vector_search_nprobe` / `vector_rerank_factor`: query-time IVF search settings, which HNSW queries ignore; the values `8` and `4` are SereneDB's documented IVF defaults. A setting the server does not define is skipped rather than failing the connection: SereneDB `26.12` replaced `sdb_rerank_factor` with `sdb_ann_rescore_width`.
- `serenedb.hybrid_alpha`, `hybrid_rrf_k`, and `hybrid_candidates`: weighted RRF blend and candidate depth

### Weaviate Config
- `weaviate.url`: server URL (default: `http://127.0.0.1:8080`)
- `weaviate.api_key` / `weaviate.api_key_file`: optional API key
- `weaviate.collection_name`: combined collection name used for full-text, vector, and hybrid search
- `weaviate.text_fields`: text fields used by lexical and hybrid search
- `weaviate.vector_field`: vector field name used when importing cached embeddings
- `weaviate.vector_distance`: vector distance metric for the collection schema
- `weaviate.hybrid_alpha`: hybrid alpha passed to Weaviate hybrid search

### Vespa Config
- `vespa.url`: query/document endpoint (default: `http://127.0.0.1:8081`)
- `vespa.deploy_url`: configserver deploy endpoint (default: `http://127.0.0.1:19071`)
- `vespa.collection_name`: logical collection name used for full-text, vector, and hybrid search
- `vespa.text_fields`: text fields indexed for BM25-style lexical and hybrid search
- `vespa.vector_field`: tensor field name used for dense retrieval
- `vespa.vector_distance`: Vespa distance metric (`angular`, etc.)
- `vespa.hybrid_alpha`: hybrid alpha baked into the generated Vespa rank profile
- `vespa.app_name`: generated application name used during deploy
- `vespa.namespace`: Vespa document namespace
- `vespa.package_dir`: local generated application package/registry directory

### Inheritance Mode
- use top-level named entries (`manticore`, `qdrant`, `manticore_bm25`, ...).
- derived entries define `base: "<entry_name>"` and only overrides.
- any unspecified field is inherited from base.
- keys are flat; loader routes them to the right section automatically.
- optional mode filter: set `type: "vector"`, `type: "hybrid"`, or `type: "full-text"` on an entry (or its base) to expose only that mode in interactive `bench index`/`bench run`.

Example:
```yaml
manticore:
  table_profile: "relevance"

manticore_bm25:
  base: "manticore"
  search_options: "ranker=bm25"

qdrant:
  index_layout: "combined"
  bm25_collection: "trec_covid_qdrant"
  dense_collection: "trec_covid_qdrant"

qdrant_bq:
  base: "qdrant"
  bm25_collection: "trec_covid_qdrant_bq"
  dense_collection: "trec_covid_qdrant_bq"
  dense_binary_quantization: true

manticore_vector_only:
  base: "manticore"
  type: "vector"
```

### Configured Index/Collection Defaults
- Manticore full-text table (`manticore.fulltext_table`):
  - columns `id, doc_id, title, abstract, doi, date`
  - `profile='relevance'` by default, plus any options from `manticore.fulltext_options`
- Manticore vector table (`manticore.vector_table`):
  - same fields + `FLOAT_VECTOR`
  - `KNN_TYPE='hnsw'`
  - `HNSW_SIMILARITY` from config (`manticore.vector_similarity`)
  - optional `quantization` from config (`vector_quantization`)
  - indexing is cache-first; cache misses are an error until you run `bench prepare`
- Qdrant combined collection defaults:
  - `qdrant.bm25_collection` and `qdrant.dense_collection` name the same physical collection in bundled profiles
  - points keyed by document `id`
  - the Qdrant client FastEmbed integration uses the `Qdrant/bm25` model to generate sparse vectors for indexing/querying
  - Qdrant stores and scores those sparse vectors natively; the IDF modifier is applied from collection statistics
  - dense vector field from `qdrant.dense_vector_name` (default `dense`)
  - distance metric: cosine
  - vector dimensionality inferred from cached vectors
  - payload fields: `doc_id`, `title`, `abstract`, `doi`, `date`
  - vectors are loaded from local vector cache
  - hybrid indexing writes the sparse and dense named vectors on every point
  - hybrid querying sends sparse and dense prefetches in one Query API request and applies native weighted RRF in Qdrant
  - the hybrid build supports all three run modes; a vector-only build is rejected for a shared collection because it would remove BM25
  - a full-text-only build is still available, but recreates the collection without dense vectors and is protected by CLI and backend guards
- Meilisearch indexes:
  - combined index name: `meilisearch.index_name`
  - lexical, vector, and hybrid all use the same physical index
  - lexical and hybrid use `searchable_attributes`, `ranking_rules`, `stop_words`, `synonyms`, and `typo_tolerance`
  - vector and hybrid use a `userProvided` embedder and load document vectors from the local SQLite vector cache
- OpenSearch indexes:
  - combined index name: `opensearch.index_name`
  - lexical, vector, and hybrid all use the same physical index
  - vector and hybrid use a `knn_vector` field and load document vectors from the local SQLite vector cache
  - hybrid queries use the native top-level `hybrid` query and a deterministic,
    lazily created search pipeline containing `score-ranker-processor` with
    weighted RRF; creating or changing this pipeline does not require reindexing
- Elasticsearch indexes:
  - combined index name: `elasticsearch.index_name`
  - lexical, vector, and hybrid all use the same physical index
  - vector and hybrid use a `dense_vector` field and load document vectors from the local SQLite vector cache
- Typesense collections:
  - combined collection name: `typesense.collection_name`
  - lexical, vector, and hybrid all use the same physical collection
  - vector and hybrid load document vectors from the local SQLite vector cache
- Milvus collections:
  - combined collection name: `milvus.collection_name`
  - configured `text_fields` are concatenated into one analyzed `TEXT`; a native BM25 function writes its sparse representation
  - vector mode builds the same collection with both sparse BM25 and cached dense-vector fields, enabling native RRF hybrid search
- SereneDB tables:
  - lexical, vector, and hybrid modes share one table and one inverted index relation
  - an English text-search dictionary supplies token normalization and stemming for BM25
  - vector profiles build an HNSW index (sq8) over cached vectors; hybrid queries rank the BM25 and vector candidate lists and fuse them with weighted RRF in one server-side SQL statement (CTEs, `ROW_NUMBER()`, `UNION ALL`), like MariaDB
- Weaviate collections:
  - combined collection name: `weaviate.collection_name`
  - lexical, vector, and hybrid all use the same physical collection/class
  - vector and hybrid load document vectors from the local SQLite vector cache
- Vespa collections:
  - combined logical collection name: `vespa.collection_name`
  - lexical, vector, and hybrid all use the same generated Vespa schema/document type
  - indexing auto-generates and redeploys a local Vespa application package
  - full-text-only builds use a one-dimensional placeholder tensor; a later vector build deploys the cached embedding dimension with a one-deployment `field-type-change` validation override and then re-feeds every document
  - vector and hybrid load document vectors from the local SQLite vector cache
- Note: native BM25 mode may download model artifacts on first use.

## Engine Setup

Engine containers are defined in:
- `compose.yaml`

Use the interactive engine window:
```bash
bench engines
```

or open `bench` and choose:
- `Engines`

What the engine window does:
- shows all configured engines as a list
- shows whether each engine is `running`, `starting`, `stopping`, or `stopped`
- shows readiness, uptime, and current Docker load
- lets you start/stop the selected engine with `ENTER`
- refreshes every second

Container lifecycle policy:
- engines are started with Docker Compose services from `compose.yaml`
- when you stop an engine from the UI, its container is removed
- persistent state is kept in the bind-mounted `data/...` directories

The services currently managed there are:
- `manticore`
- `qdrant`
- `meilisearch`
- `opensearch`
- `elasticsearch`
- `typesense`
- `milvus`
- `mariadb`
- `serenedb`
- `weaviate`
- `vespa`

Notes:
- OpenSearch still needs the `opensearch-knn` plugin, and the provided service image includes it.
- Before starting OpenSearch for the first time, prepare the host data directory:
  ```bash
  mkdir -p data/opensearch_data
  chmod -R 777 data/opensearch_data
  ```
  OpenSearch itself runs as a non-root user, so the bind-mounted host directory must already be writable.
- Before starting Elasticsearch for the first time, prepare the host data directory:
  ```bash
  mkdir -p data/elasticsearch_data
  chmod -R 777 data/elasticsearch_data
  ```
  The bundled service maps Elasticsearch to `http://127.0.0.1:9201`.
- Typesense uses the local development API key `xyz` by default in both `compose.yaml` and `config.yaml`.
- Milvus runs in standalone mode at `http://127.0.0.1:19530`, with embedded etcd and local storage under `data/milvus_data`.
- Before starting Milvus for the first time, prepare the host data directory:
  ```bash
  mkdir -p data/milvus_data
  sudo chown -R 999:999 data/milvus_data
  chmod -R 755 data/milvus_data
  ```
  The Milvus container runs as user `milvus` (`999:999`), so the bind-mounted host directory must be writable by that uid/gid.
- MariaDB uses `127.0.0.1:3307`, database `search_quality_benchmark`, and local development credentials `bench`/`bench` by default.
- SereneDB uses `127.0.0.1:7890`, database/user `postgres`, and the local development password `bench`; its persistent data is stored in `data/serenedb_data`.
- Weaviate is exposed at `http://127.0.0.1:8080` by the bundled Compose service.
- Vespa is exposed at `http://127.0.0.1:8081`, with deploy API at `http://127.0.0.1:19071`.
- Before starting Vespa for the first time, prepare the host bind-mount directories:
  ```bash
  mkdir -p data/vespa_data data/vespa_logs
  sudo chown -R 1000:1000 data/vespa_data data/vespa_logs
  chmod -R 755 data/vespa_data data/vespa_logs
  ```
  The Vespa container runs as user `vespa` (`1000:1000`), so both mounted directories must be writable by that uid/gid.
- Meilisearch lexical search is not BM25 in the same sense as Manticore or Qdrant sparse BM25, so treat it as a separate retrieval model in reports.


## Vector Cache

Vector cache is stored as SQLite files referenced by profile `vector_cache_path`.

Recommended defaults in this repo:
- `vector_cache/trec-covid-openai.sqlite`
- `vector_cache/msmarco-passage-embeddings.sqlite`
- `vector_cache/msmarco-lite-openai.sqlite`

This directory is important:
- regenerating cache can take a long time and may cost money (for API-based models),
- keep backups if you rely on expensive embeddings.

Populate cache with:
```bash
bench --config config.yaml prepare --source beir/trec-covid
```

For TREC-COVID this command prepares all three official topic fields and checks
all 150 query-text cache entries (50 topics x 3 fields). It is incremental:
existing document and query vectors with the same normalized text, model, and
similarity remain in place, and only cache misses are sent to the embedding
provider. Adding query formulations therefore does not require document
re-embedding or engine reindexing.

Behavior:
- cache key = `md5(normalized_text + model + hnsw_similarity)`,
- normalized text = selected `vector_from` fields joined with single spaces,
- query embeddings use the same cache (same keying by normalized text + model + similarity)
- Manticore vector indexing:
  - uses cache only,
  - fails on cache misses,
  - reuses the same cached document/query vectors as the other engines for fair comparison.
- Qdrant vector-capable indexing:
  - uses cache only,
  - fails on cache misses,
  - uses the hybrid build for bundled combined collections, populating both native BM25 sparse vectors and cached dense vectors.
- Meilisearch vector indexing:
  - uses cache only,
  - fails on cache misses,
  - reuses the same cached document/query vectors as the other engines for fair comparison.
- OpenSearch vector indexing:
  - uses cache only,
  - fails on cache misses.
- Typesense vector indexing:
  - uses cache only,
  - fails on cache misses.
- Milvus vector indexing:
  - uses cache only and fails on cache misses,
  - creates a combined collection with native BM25 and dense indexes so the same target supports lexical, vector, and hybrid runs.
- MariaDB vector indexing:
  - requires MariaDB 11.7 or newer (the bundled service uses MariaDB 11.8 LTS),
  - uses `index_timeout_seconds` for ingestion; index DDL uses an unbounded socket and is actively monitored every `index_progress_interval_seconds`, so a healthy long-running build is not disconnected,
  - reports the server's `PROCESSLIST` stage, stage progress, state, and connection ID while FULLTEXT and VECTOR indexes are built,
  - sends cached vectors as packed `float32` values instead of server-side JSON parsing,
  - the bundled container defaults to a 32 GiB InnoDB buffer pool and an 8 GiB per-index HNSW cache; override these with `MARIADB_INNODB_BUFFER_POOL_SIZE` and `MARIADB_MHNSW_MAX_CACHE_SIZE`,
  - creates a combined InnoDB table with FULLTEXT and VECTOR indexes,
  - uses cache only and fails on cache misses,
  - executes hybrid retrieval and weighted reciprocal-rank fusion in one server-side SQL statement (`hybrid_candidates`, `hybrid_rrf_k`, `hybrid_alpha`); this is query-time-only and does not require reindexing.
- SereneDB vector indexing:
  - uses the shared cache only and fails on cache misses,
  - stores the cached vectors in a fixed-size `FLOAT[N]` column,
  - sends vectors as binary query parameters, which is much cheaper than text-encoding 4096 floats per row,
  - creates a combined BM25 + vector (HNSW in bundled profiles) inverted index,
  - finishes the build with `VACUUM (REFRESH_TABLE)`, or with `VACUUM (FLUSH_TABLE)` on SereneDB `26.12` and newer, which replaced `REFRESH_*` with `FLUSH_*`,
  - bundled runs query the HNSW index (`vector_query_mode: index`) with a plain `ORDER BY distance LIMIT k` and break distance ties client-side; SereneDB walks the ANN index only for that form, and a secondary sort key such as `id` makes it scan every stored vector, which is why `exact` mode keeps `ORDER BY distance, id`,
  - uses server-side weighted reciprocal-rank fusion for hybrid queries (`hybrid_rrf_k`, `hybrid_alpha`, `hybrid_candidates`); the vector branch keeps the plain `ORDER BY distance LIMIT k` form.

SereneDB lexical queries use `has_any_tokens` with the configured minimum-match
ratio for both full-text runs and the lexical branch of hybrid runs. Short
queries naturally resolve to `min_match = 1`; longer queries retain every term
while requiring a modest subset to match. The effective integer and ratio are
recorded in diagnostics, and the ratio is included in the run's model label.

## Benchmark Report Methodology

The interactive report compares completed runs across selected engines and
datasets. Its filters affect the leaderboard, matrix, dataset explorer, raw-run
table, and exports.

TREC-COVID appears as three separate logical dataset cohorts, one for each
official query field. New artifacts identify the cohort explicitly. Legacy
artifacts are migrated at read time: full-text results join
`trec-covid-query`, while vector and hybrid results join
`trec-covid-narrative`. Reports therefore expose the currently missing cells
without relabeling old results. Dataset-family-weighted global aggregates give
the three views together the same weight as one ordinary dataset family.

The older `short`/`long`/`same` cohort logic remains for non-TREC prepared
datasets and historical artifact compatibility.

### Search modes

`Best available` selects the highest-quality completed mode separately for each
engine and dataset. Select `Full text`, `Vector`, or `Hybrid` when every result
must use the same search mode.

### Quality Index

The report first calculates a relative score for each selected dataset:

```text
relative[dataset, engine] = engine_score / best_observed_score
family_score[family, engine] = mean(relative scores in that family)
quality_index[engine] = 100 × mean(family scores)
```

Every selected dataset family receives equal weight; logical views within one
family split that family's weight. An engine is ranked only when it has a
completed result for every selected dataset view; incomplete engines remain
visible with their coverage. The reference winner comes from the full report
engine set and is not recalculated when an engine is hidden.

The recommended-metric view uses `NDCG@10` for most datasets and `MRR@10` for
MS MARCO. The Quality Index combines their relative scores, not their raw metric
values.

### Performance and statistical limits

These runs use concurrency `1` and one repeat. QPS therefore represents the
observed single-client query rate rather than maximum throughput. One repeat
cannot estimate run-to-run variance, so small quality or latency differences
should be treated cautiously.

A missing matrix cell means that the report has no completed run for that
engine, dataset, and selected search mode. It does not distinguish an
unsupported operation from an aborted or unattempted run.

## Metrics

This benchmark reports two metric groups:
- quality metrics (how relevant the returned ranking is against dataset qrels),
- performance metrics (how fast and stable query/index execution is).

Configured in `metrics` section:

```yaml
metrics:
  enabled:
    - "ndcg@10"
    - "ndcg@20"
    - "map@10"
    - "mrr@10"
    - "p@20"
    - "recall@100"
    - "latency"
    - "qps"
    - "error_rate"
  ndcg_ks: [10, 20]
  map_k: 10
  mrr_k: 10
  precision_k: 20
  recall_k: 100
```

Meaning:
- `ndcg@k`: ranking quality at top-k with graded relevance.
- `map@k`: average precision at top-k across topics.
- `mrr@k`: mean reciprocal rank at top-k (first relevant hit rank quality).
- `p@k`: precision at top-k (fraction of top-k docs that are relevant).
- `recall@k`: fraction of all relevant docs found in top-k.
- `latency_p50/p95/p99`: median and tail query latency.
- `qps`: successful queries per second.
- `error_rate`: failed queries / total queries.

`ndcg@20` is supported through `metrics.ndcg_ks`.

### NDCG@k
Asks: "Did you rank the *most* useful items highest?"
  - In this toy setup, think of graded usefulness like: `A=high`, `B=medium`, `C=low`.
  - It cares about relevance levels, not just yes/no relevance.
  - **Higher `ndcg@k` means better ordering quality near the top.**
```mermaid
flowchart TB
  subgraph L["Low NDCG (bad order)"]
    direction TB
    L1["1 · X (irrelevant)"]
    L2["2 · C (low)"]
    L3["3 · A (high)"]
    L4["4 · Z (irrelevant)"]
    L5["5 · B (medium)"]
    L1 --> L2 --> L3 --> L4 --> L5
  end
  subgraph H["High NDCG (good order)"]
    direction TB
    H1["1 · A (high)"]
    H2["2 · B (medium)"]
    H3["3 · C (low)"]
    H4["4 · X (irrelevant)"]
    H5["5 · Z (irrelevant)"]
    H1 --> H2 --> H3 --> H4 --> H5
  end
  classDef g0 fill:#e6edf5,stroke:#e6edf5,color:#111;
  classDef g1 fill:#cfdceb,stroke:#cfdceb,color:#111;
  classDef g2 fill:#9fc0df,stroke:#9fc0df,color:#111;
  classDef g3 fill:#5f9fd7,stroke:#5f9fd7,color:#111;
  class L1,L4,H4,H5 g0;
  class L2,H3 g1;
  class L5,H2 g2;
  class L3,H1 g3;
```

Color legend (for all diagrams in this section):
```mermaid
flowchart LR
  G0["irrelevant"]
  G1["low relevance"]
  G2["relevant"]
  G3["high relevance"]
  G0 --- G1 --- G2 --- G3
  classDef g0 fill:#e6edf5,stroke:#e6edf5,color:#111;
  classDef g1 fill:#cfdceb,stroke:#cfdceb,color:#111;
  classDef g2 fill:#9fc0df,stroke:#9fc0df,color:#111;
  classDef g3 fill:#5f9fd7,stroke:#5f9fd7,color:#111;
  class G0 g0;
  class G1 g1;
  class G2 g2;
  class G3 g3;
```

### MAP@k
Asks: "Did useful things appear early, not buried?"
  - In the **low-MAP diagram** (`X, Y, Z, A, B`), useful videos `A` and `B` appear late (ranks 4 and 5).
  - In the **high-MAP diagram** (`A, B, X, Y, Z`), they appear early (ranks 1 and 2).
  - Early useful hits give better precision scores.
  - **Higher `map@k` means relevant docs appear earlier and more consistently.**
```mermaid
flowchart TB
  subgraph ML["Low MAP (late hits)"]
    direction TB
    ML1["1 · X"]
    ML2["2 · Y"]
    ML3["3 · Z"]
    ML4["4 · A"]
    ML5["5 · B"]
    ML1 --> ML2 --> ML3 --> ML4 --> ML5
  end
  subgraph MH["High MAP (early hits)"]
    direction TB
    MH1["1 · A"]
    MH2["2 · B"]
    MH3["3 · X"]
    MH4["4 · Y"]
    MH5["5 · Z"]
    MH1 --> MH2 --> MH3 --> MH4 --> MH5
  end
  classDef noRel fill:#e6edf5,stroke:#e6edf5,color:#111;
  classDef yesRel fill:#6ea8dc,stroke:#6ea8dc,color:#111;
  class ML1,ML2,ML3,MH3,MH4,MH5 noRel;
  class ML4,ML5,MH1,MH2 yesRel;
```

### MRR@k
Asks: "How early is the first relevant result?"
  - It only looks at the **first** relevant hit.
  - Formula intuition: `RR = 1 / (rank of first relevant)`, then average over queries.
  - If first relevant is at rank 1, score is `1.0`; at rank 5, score is `0.2`.
  - **Higher `mrr@k` means users see a good answer sooner.**
```mermaid
flowchart TB
  subgraph MRL["Low MRR (first hit is late)"]
    direction TB
    MRL1["Top-5: X, Y, Z, W, A"]
    MRL2["First relevant: A at rank 5"]
    MRL3["RR = 1/5 = 0.20"]
    MRL1 --> MRL2 --> MRL3
  end
  subgraph MRH["High MRR (first hit is early)"]
    direction TB
    MRH1["Top-5: A, X, Y, Z, W"]
    MRH2["First relevant: A at rank 1"]
    MRH3["RR = 1/1 = 1.00"]
    MRH1 --> MRH2 --> MRH3
  end
  classDef low fill:#dce8f4,stroke:#dce8f4,color:#111;
  classDef high fill:#79addd,stroke:#79addd,color:#111;
  class MRL1,MRL2,MRL3 low;
  class MRH1,MRH2,MRH3 high;
```

### P@k
Asks: "Out of the top-`k` results, how many are relevant?"
  - Example with `k=5` and ranked list `X, A, Y, B, Z`: only `A` and `B` are relevant.
  - So `P@5 = 2/5 = 0.40`.
  - **Higher `p@k` means cleaner top-`k` results (less noise near the top).**
```mermaid
flowchart TB
  subgraph PL["Low P@5"]
    direction TB
    PL1["Top-5: X, A, Y, B, Z"]
    PL2["Relevant in top-5: {A,B}"]
    PL3["P@5 = 2/5 = 0.40"]
    PL1 --> PL2 --> PL3
  end
  subgraph PH["High P@5"]
    direction TB
    PH1["Top-5: A, B, C, X, Y"]
    PH2["Relevant in top-5: {A,B,C}"]
    PH3["P@5 = 3/5 = 0.60"]
    PH1 --> PH2 --> PH3
  end
  classDef low fill:#dce8f4,stroke:#dce8f4,color:#111;
  classDef high fill:#79addd,stroke:#79addd,color:#111;
  class PL1,PL2,PL3 low;
  class PH1,PH2,PH3 high;
```

### Recall@k
Asks: "Did you find most useful things?"
  - In the toy example: found `2` out of `3` useful videos in top-5 (`Recall@5 = 2/3`).
  - **Higher `recall@k` means you miss fewer relevant docs in top-`k`.**
  - TREC-COVID note: `Recall@100` can look numerically low even for decent systems, because each topic often has hundreds of relevant documents in qrels. With only top-100 retrieved docs, the score is naturally compressed (for example, values around `0.08-0.14` are normal in this benchmark setup).
```mermaid
flowchart TB
  subgraph RL["Low Recall"]
    direction TB
    RL1["Relevant: {A,B,C}"]
    RL2["Found in top-k: {A,B}"]
    RL3["Missed: {C}"]
    RL4["Recall@k = 2/3"]
    RL1 --> RL2 --> RL3 --> RL4
  end
  subgraph RI["Ideal Recall"]
    direction TB
    RI1["Relevant: {A,B,C}"]
    RI2["Found in top-k: {A,B,C}"]
    RI3["Missed: {}"]
    RI4["Recall@k = 3/3 = 1.0"]
    RI1 --> RI2 --> RI3 --> RI4
  end
  classDef low fill:#dce8f4,stroke:#dce8f4,color:#111;
  classDef ideal fill:#79addd,stroke:#79addd,color:#111;
  class RL1,RL2,RL3,RL4 low;
  class RI1,RI2,RI3,RI4 ideal;
```

## Known Limitations

### Non-Embeddable Documents

Some documents may have `NULL` in vector cache and are skipped in vector indexing.
Typical causes:
- input exceeds embedding model context limit,
- provider-side response cannot be parsed as a vector for specific inputs.

In those cases, full-text and vector row counts can differ slightly by design.

### Shared Query Embedding Source (Parity Constraint)

Vector query embeddings are intentionally shared across engines in this benchmark.

Reason:
- we want Manticore and Qdrant vector runs to use identical query vectors for fair comparison.

Implementation:
- both Manticore and Qdrant vector queries use explicit query vectors,
- query vectors are looked up in SQLite vector cache first,
- cache misses are generated via `ManticoreClient.embed_texts(...)` and saved back to the same SQLite cache.

Note:
- this is a benchmark design choice for parity, not a statement about Qdrant capabilities.

## Output Paths

Per benchmark run:
- `artifacts/<run_id>/metrics.json`: aggregated run-level metrics (quality + latency/QPS/error), query-variant identity, `hybrid_implementation: native|non-native` for new hybrid runs, plus the engine version, configured image, image creation timestamp, and—when Docker exposes them—the immutable image ID and registry digest captured for that run.
- `artifacts/<run_id>/per_query.csv`: one row per evaluated query with per-query quality and timing fields.
- `artifacts/<run_id>/summary.md`: human-readable single-run report.
- `artifacts/<run_id>/diagnostics.json`: sampled query diagnostics (query plans/profiles or backend debug details).

The September 2026 artifacts were backfilled with the then-current Compose
image tags and local Docker image creation timestamps, and use
`engine_version_source: "compose_backfill"`. Older artifacts remain without
version metadata because their engine versions are unknown.

The interactive report has no date cutoff: it includes artifacts with a
concrete `engine_version` and omits artifacts whose version is missing,
unknown, or only the floating `latest` tag.

Combined report (`bench report`):
- default output path: `artifacts/report-YYYYMMDD-HHMMSS.md`
- interactive output path: `artifacts/report-YYYYMMDD-HHMMSS/index.html`
- custom output path: use `bench report --output <path>`
- use `--markdown-only` to skip HTML generation

## Interactive report implementation

- Source: `src/bench/interactive_report.py`.
- Canonical generated output: `docs/index.html`, committed and served by
  GitHub Pages (branch deploy from the `/docs` folder; `docs/.nojekyll` skips
  Jekyll). The custom domain is configured in the repository's Pages settings.
- Visual design: the manticoresearch.com palette (olive accent, Poppins) with a
  light default theme and an opt-in dark theme stored in `localStorage` under
  `search-quality-benchmark-theme`; an inline `<head>` script applies the saved theme
  before first paint. No logo. Poppins is inlined from
  `src/bench/report_fonts/` (SIL OFL, see `OFL.txt`) as base64 `woff2`, so the
  file stays standalone.
- Theme-dependent chart colors (heat-map cells, scatter/latency strokes,
  uplift bars) are CSS variables, never hard-coded in the script.
- Leaderboard rank is fixed by benchmark quality (family-weighted Mean
  relative, then Quality floor, wins, coverage, name) among engines covering
  every selected cohort; sorting by Rank, Engine, Mean relative, Quality floor
  or Dataset wins reorders rows without renumbering. The default is Rank
  ascending with unranked engines last; URL keys `qualitySort` and
  `qualityDirection` are omitted at their defaults, and Reset restores them.
- Visible single-value `<select>`s are hidden and driven by keyboard-accessible
  custom dropdowns (`enhanceSelect`, `syncSingleSelects`); the native select
  stays the source of truth and fires its usual `change` event.
- Inputs: individual `artifacts/*/metrics.json` and
  `artifacts/*/per_query.csv` files; combined Markdown reports are never inputs.
- Search-mode filtering exposes `fulltext`, `vector`, `hybrid-native`, and
  `hybrid-non-native`. Filtering uses each run's derived `modeVariant`, while
  best-run grouping continues to use the base `mode`; selecting both hybrid
  variants therefore chooses the better native/non-native result separately
  for every engine and dataset. Hybrid filtering has three states: selecting no
  hybrid variant imposes no hybrid constraint; selecting exactly one restricts
  the engine cohort to engines supporting that implementation, after which
  selected full-text/vector runs may compete on every dataset where they exist;
  selecting both imposes no eligibility constraint, collapses
  native/non-native hybrid to the better result, and retains selected
  full-text/vector-only cells. Engine capabilities are explicit in the report
  data: Qdrant, MariaDB, and SereneDB support both classes across artifact
  history, and the other bundled hybrid engines are native.
- `hybrid-non-native` is an opt-in report mode. It is removed from
  `meta.defaultModes` even when the selected default artifacts contain such a
  run, so initial page load and `Reset` leave its checkbox unchecked. Results
  remain in report data and can be enabled explicitly, including through URL
  state or the `All incl. non-native` action. While enabled, the UI shows a
  persistent comparability warning explaining that the benchmark client fused
  separate result sets and that these measurements are exploratory rather than
  directly comparable with native engine hybrid results.
- New hybrid artifacts record `hybrid_implementation`. For legacy artifacts,
  classify unmarked MariaDB and SereneDB hybrid as non-native; MariaDB and
  SereneDB `fusion=server-rrf` is native/server-side. Classify Qdrant by its model label
  (`fusion=native-rrf` is native, older `fusion=rrf` is non-native); the other
  bundled hybrid engines are native. A recorded field takes priority over
  legacy inference.
- TREC-COVID comparison cohorts use the logical dataset IDs
  `trec-covid-query`, `trec-covid-question`, and `trec-covid-narrative`.
  Full-text, vector, and hybrid results can share a logical dataset cell only
  when they used that same official field.
- Map legacy physical `beir/trec-covid` artifacts to `query` for full-text and
  `narrative` for vector/hybrid. Never infer a legacy `question` result.
- Retain the `short`/`long`/`same` query-variant handling for non-TREC datasets
  and older schemas.
- Cohort rule: include runs with a concrete `engine_version`; reject missing,
  `unknown`, `n/a`, `none`, `null`, and floating `latest` values. Do not add a
  date window.
- Identity rule: exclude artifacts whose engine is `manticore`; retain
  `columnar` and display it as Manticore.
- Engine discovery is data-driven: every other non-empty engine key in an
  eligible artifact is included. Known engines may have display-name
  overrides, while unknown keys receive a title-cased fallback label. The HTML
  assigns colors from the engines present in `DATA.systems`: `ENGINE_COLORS`
  holds optional per-theme overrides for known engines (Manticore uses the
  brand olive), and every other engine gets a palette or generated hue, so a
  new engine never needs a template change.
- The report is standalone. Do not add external JavaScript, fonts, analytics,
  chart services, or runtime data requests.
- `bench report` invokes this generator and passes selected run IDs only as the
  initial filters. The generated HTML still embeds the complete eligible
  cohort so filters can be changed later.
- Long query text must remain embedded in full. The table may clamp its preview
  visually, but expansion must reveal the original query.
- Keep internal run IDs and artifact links out of the public interface.
- The page head carries Open Graph and Twitter card tags pointing to
  `docs/images/social-preview-1280x640.png`, served from the site root as
  `/images/social-preview-1280x640.png`. That image is the only copy of the top
  scores outside the report data; replace it when the ranking changes.

Rebuild the canonical report from the repository root:

```bash
python3 src/bench/interactive_report.py
```

The generator needs the artifacts, so run it where they live (the benchmark
host) and commit the resulting `docs/index.html`. When changing the HTML
template, compare the new output with the committed `docs/index.html` after
replacing the embedded `report-data` JSON with a stable placeholder.
Differences in `meta.generatedAt` are expected; unexplained UI, CSS, or
JavaScript differences are not.
