from __future__ import annotations

import math
import re
from typing import Any

import psycopg
from psycopg.rows import dict_row

from .config import SereneDBConfig


_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOCUMENT_FIELDS = {"title", "abstract"}
_VECTOR_OPERATORS = {
    "cosine": "<=>",
    "l2": "<->",
    "l1": "<+>",
    "ip": "<#>",
}


def _identifier(value: str, *, label: str) -> str:
    name = str(value or "").strip()
    if not _IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Invalid SereneDB {label}: {value!r}")
    return f'"{name}"'


class SereneDBBackend:
    """PostgreSQL-wire client for SereneDB full-text, vector and hybrid search."""

    def __init__(self, cfg: SereneDBConfig):
        self.cfg = cfg
        self._conn: psycopg.Connection[dict[str, Any]] | None = None
        self.skipped_settings: list[str] = []

    def _connection(self) -> psycopg.Connection[dict[str, Any]]:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(
                host=str(self.cfg.host or "127.0.0.1"),
                port=int(self.cfg.port),
                user=str(self.cfg.user or "postgres"),
                password=str(self.cfg.password or ""),
                dbname=str(self.cfg.database or "postgres"),
                connect_timeout=max(1, int(self.cfg.connect_timeout_seconds)),
                autocommit=True,
                row_factory=dict_row,
            )
            self._apply_search_settings(self._conn)
        return self._conn

    def _apply_search_settings(self, conn: psycopg.Connection[dict[str, Any]]) -> None:
        settings: list[tuple[str, int]] = []
        if int(self.cfg.vector_search_nprobe) > 0:
            settings.append(("sdb_ivf_search_nprobe", int(self.cfg.vector_search_nprobe)))
        if int(self.cfg.vector_rerank_factor) >= 0:
            settings.append(("sdb_rerank_factor", int(self.cfg.vector_rerank_factor)))
        if not settings:
            return
        with conn.cursor() as cur:
            # Skip settings the server version does not define: SereneDB 26.12
            # removed sdb_rerank_factor (sdb_ann_rescore_width replaced it).
            cur.execute(
                "SELECT name FROM pg_settings WHERE name = ANY(%s)",
                ([name for name, _ in settings],),
            )
            known = {str(row["name"]) for row in cur.fetchall()}
            self.skipped_settings = [name for name, _ in settings if name not in known]
            for name, value in settings:
                if name in known:
                    cur.execute(f"SET {name} = {value}")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def connection_target(self) -> str:
        return f"{self.cfg.host}:{int(self.cfg.port)}/{self.cfg.database}"

    def ensure_accessible(self) -> None:
        try:
            with self._connection().cursor() as cur:
                cur.execute("SELECT version() AS version")
                cur.fetchone()
        except Exception as exc:
            raise RuntimeError(
                f"SereneDB is not reachable at {self.connection_target()}: {exc}"
            ) from exc

    def table_name(self) -> str:
        return str(self.cfg.table_name or "").strip()

    def index_name(self) -> str:
        return f"{self.table_name()}_idx"

    def dictionary_name(self) -> str:
        return f"{self.table_name()}_en"

    def _table_sql(self) -> str:
        return _identifier(self.table_name(), label="table name")

    def _index_sql(self) -> str:
        return _identifier(self.index_name(), label="index name")

    def _dictionary_sql(self) -> str:
        return _identifier(self.dictionary_name(), label="dictionary name")

    def _vector_field_sql(self) -> str:
        return _identifier(self.cfg.vector_field, label="vector field")

    def _text_fields(self) -> list[str]:
        fields = [str(value or "").strip() for value in self.cfg.text_fields]
        if not fields or any(field not in _DOCUMENT_FIELDS for field in fields):
            raise ValueError("SereneDB text_fields must contain title and/or abstract")
        return list(dict.fromkeys(fields))

    def _vector_metric(self) -> str:
        metric = str(self.cfg.vector_metric or "cosine").strip().lower()
        if metric not in _VECTOR_OPERATORS:
            raise ValueError("SereneDB vector_metric must be cosine, l2, l1, or ip")
        return metric

    def _vector_operator(self) -> str:
        return _VECTOR_OPERATORS[self._vector_metric()]

    def _vector_source_sql(self) -> str:
        mode = str(self.cfg.vector_query_mode or "exact").strip().lower()
        if mode == "exact":
            return self._table_sql()
        if mode == "index":
            return self._index_sql()
        raise ValueError("SereneDB vector_query_mode must be exact or index")

    def table_exists(self, table_name: str | None = None) -> bool:
        name = str(table_name or self.table_name())
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = %s LIMIT 1",
                (name,),
            )
            return cur.fetchone() is not None

    def index_exists(self) -> bool:
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT 1 FROM pg_indexes "
                "WHERE schemaname = current_schema() AND indexname = %s LIMIT 1",
                (self.index_name(),),
            )
            return cur.fetchone() is not None

    def table_has_fulltext(self, _table_name: str | None = None) -> bool:
        return self.index_exists()

    def table_has_vector(self, _table_name: str | None = None) -> bool:
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT indexdef FROM pg_indexes "
                "WHERE schemaname = current_schema() AND indexname = %s LIMIT 1",
                (self.index_name(),),
            )
            row = cur.fetchone()
        if not row:
            return False
        indexdef = str(row.get("indexdef") or "").lower()
        return self.cfg.vector_field.lower() in indexdef and any(
            marker in indexdef for marker in (" ivf", " hnsw")
        )

    def recreate_table(self, *, dimension: int | None = None) -> None:
        table = self._table_sql()
        index = self._index_sql()
        dictionary = self._dictionary_sql()
        with self._connection().cursor() as cur:
            cur.execute(f"DROP INDEX IF EXISTS {index}")
            cur.execute(f"DROP TABLE IF EXISTS {table}")
            cur.execute(f"DROP TEXT SEARCH DICTIONARY IF EXISTS {dictionary}")
            columns = [
                '"id" BIGINT PRIMARY KEY',
                '"doc_id" VARCHAR NOT NULL',
                '"title" VARCHAR NOT NULL',
                '"abstract" VARCHAR NOT NULL',
                '"doi" VARCHAR NOT NULL',
                '"date" VARCHAR NOT NULL',
            ]
            if dimension is not None:
                if int(dimension) <= 0:
                    raise ValueError("SereneDB vector dimension must be positive")
                columns.append(
                    f"{self._vector_field_sql()} FLOAT[{int(dimension)}] NOT NULL"
                )
            cur.execute(f"CREATE TABLE {table} ({', '.join(columns)})")

    def create_search_index(self, *, with_vector: bool) -> None:
        table = self._table_sql()
        index = self._index_sql()
        dictionary = self._dictionary_sql()
        text_specs = [
            f"{_identifier(field, label='text field')} {dictionary}"
            for field in self._text_fields()
        ]
        specs = ['"id"', '"doc_id"', *text_specs]
        if with_vector:
            index_type = str(self.cfg.vector_index_type or "ivf").strip().lower()
            if index_type not in {"ivf", "hnsw"}:
                raise ValueError("SereneDB vector_index_type must be ivf or hnsw")
            vector_options = [f"metric = '{self._vector_metric()}'"]
            quantization = str(self.cfg.vector_quantization or "").strip().lower()
            if quantization:
                if quantization not in {"none", "sq8", "sq4", "pq", "rabitq", "tq"}:
                    raise ValueError("Unsupported SereneDB vector_quantization")
                vector_options.append(f"quant = '{quantization}'")
            specs.append(
                f"{self._vector_field_sql()} {index_type} ({', '.join(vector_options)})"
            )
        with self._connection().cursor() as cur:
            cur.execute(
                f"CREATE TEXT SEARCH DICTIONARY {dictionary} AS "
                "split_text(case := 'lower') "
                "| normalize_tokens('en_US.UTF-8', accent := false) "
                "| stem_words('en_US.UTF-8') "
                "WITH (frequency, position)"
            )
            cur.execute(
                f"CREATE INDEX {index} ON {table} USING inverted ({', '.join(specs)})"
            )
            try:
                cur.execute(f"VACUUM (REFRESH_TABLE) {table}")
            except psycopg.errors.SyntaxError:
                # SereneDB 26.12 makes committed rows searchable at once and
                # replaced REFRESH_* with FLUSH_*, which writes buffered rows
                # to the table's segments.
                cur.execute(f"VACUUM (FLUSH_TABLE) {table}")

    def bulk_index(self, docs: list[dict[str, Any]], *, with_vector: bool) -> int:
        if not docs:
            return 0
        columns = ['"id"', '"doc_id"', '"title"', '"abstract"', '"doi"', '"date"']
        placeholders = ["%s"] * len(columns)
        vector_dimension = 0
        if with_vector:
            vector_dimension = len(docs[0].get(self.cfg.vector_field, []))
            if vector_dimension <= 0:
                raise ValueError("SereneDB vector document is missing its embedding")
            columns.append(self._vector_field_sql())
            # Send vectors as binary parameters: text-encoding a 4096-float list
            # costs ~4 ms per row in psycopg; binary is ~9x cheaper and stores the
            # same values.
            placeholders.append(f"%b::FLOAT[{vector_dimension}]")
        rows: list[tuple[Any, ...]] = []
        for doc in docs:
            values: list[Any] = [
                int(doc.get("id", 0)),
                str(doc.get("doc_id", "")),
                str(doc.get("title", "")),
                str(doc.get("abstract", "")),
                str(doc.get("doi", "")),
                str(doc.get("date", "")),
            ]
            if with_vector:
                vector = [float(value) for value in doc.get(self.cfg.vector_field, [])]
                if not vector:
                    raise ValueError("SereneDB vector document is missing its embedding")
                if len(vector) != vector_dimension:
                    raise ValueError("SereneDB vector dimensions are inconsistent")
                values.append(vector)
            rows.append(tuple(values))
        sql = (
            f"INSERT INTO {self._table_sql()} ({', '.join(columns)}) "
            f"VALUES ({', '.join(placeholders)})"
        )
        with self._connection().cursor() as cur:
            cur.executemany(sql, rows)
        return len(rows)

    def get_document_count(self, table_name: str | None = None) -> int:
        table = _identifier(table_name or self.table_name(), label="table name")
        with self._connection().cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS count FROM {table}")
            row = cur.fetchone() or {}
        return int(row.get("count") or 0)

    def lexical_min_match(self, query: str) -> int:
        ratio = float(self.cfg.fulltext_min_match_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(
                "SereneDB fulltext_min_match_ratio must be between 0 and 1"
            )
        tokens = str(query or "").split()
        if not tokens:
            return 0
        return max(1, int(math.ceil(len(tokens) * ratio)))

    def _lexical_predicate(self, query: str) -> tuple[str, list[Any]]:
        tokens = str(query or "").split()
        minimum = self.lexical_min_match(query)
        if minimum <= 0:
            return "FALSE", []
        predicate = " OR ".join(
            f"has_any_tokens({_identifier(field, label='text field')}, %s, {minimum})"
            for field in self._text_fields()
        )
        return predicate, [tokens] * len(self._text_fields())

    def search_lexical(self, query: str, *, limit: int) -> list[dict[str, Any]]:
        text = str(query or "").strip()
        if not text or int(limit) <= 0:
            return []
        predicate, match_params = self._lexical_predicate(text)
        sql = (
            f"SELECT doc_id, BM25({self._index_sql()}.tableoid) AS score "
            f"FROM {self._index_sql()} WHERE {predicate} "
            "ORDER BY score DESC, id LIMIT %s"
        )
        params = tuple([*match_params, int(limit)])
        with self._connection().cursor() as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]

    def search_vector(self, vector: list[float], *, limit: int) -> list[dict[str, Any]]:
        values = [float(value) for value in vector]
        if not values or int(limit) <= 0:
            return []
        operator = self._vector_operator()
        ann = str(self.cfg.vector_query_mode or "exact").strip().lower() == "index"
        # SereneDB walks the ANN index only for a plain `ORDER BY <distance> LIMIT k`.
        # A secondary sort key makes it brute-force every stored vector, so exact
        # mode keeps the `id` tie-breaker and index mode breaks ties client-side.
        order_by = "distance" if ann else "distance, id"
        sql = (
            f"SELECT doc_id, {self._vector_field_sql()} {operator} "
            f"%s::FLOAT[{len(values)}] AS distance FROM {self._vector_source_sql()} "
            f"ORDER BY {order_by} LIMIT %s"
        )
        with self._connection().cursor() as cur:
            cur.execute(sql, (values, int(limit)))
            rows = [dict(row) for row in cur.fetchall()]
        if ann:
            rows.sort(key=lambda row: (float(row["distance"]), str(row["doc_id"])))
        return rows

    def search_hybrid(
        self,
        query: str,
        vector: list[float],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        text = str(query or "").strip()
        values = [float(value) for value in vector]
        if not text or not values or int(limit) <= 0:
            return []
        candidates = max(int(limit), int(self.cfg.hybrid_candidates))
        alpha = min(1.0, max(0.0, float(self.cfg.hybrid_alpha)))
        rrf_k = max(1, int(self.cfg.hybrid_rrf_k))
        predicate, match_params = self._lexical_predicate(text)
        index = self._index_sql()
        ann = str(self.cfg.vector_query_mode or "exact").strip().lower() == "index"
        # One statement: SereneDB ranks both branches and applies weighted RRF
        # server-side. The vector branch keeps the plain `ORDER BY distance LIMIT k`
        # that walks the ANN index; ties are ranked afterwards, as in search_vector.
        vector_columns = "doc_id" if ann else "doc_id, id"
        vector_order = "distance" if ann else "distance, id"
        vector_rank = "distance, doc_id" if ann else "distance, id"
        sql = (
            "WITH lexical AS ("
            "SELECT doc_id, ROW_NUMBER() OVER (ORDER BY score DESC, id) AS branch_rank FROM ("
            f"SELECT doc_id, id, BM25({index}.tableoid) AS score FROM {index} "
            f"WHERE {predicate} ORDER BY score DESC, id LIMIT %s) AS lexical_hits), "
            "semantic AS ("
            f"SELECT doc_id, ROW_NUMBER() OVER (ORDER BY {vector_rank}) AS branch_rank FROM ("
            f"SELECT {vector_columns}, {self._vector_field_sql()} {self._vector_operator()} "
            f"%s::FLOAT[{len(values)}] AS distance FROM {self._vector_source_sql()} "
            f"ORDER BY {vector_order} LIMIT %s) AS semantic_hits) "
            "SELECT doc_id, SUM(weight) AS score FROM ("
            "SELECT doc_id, %s::DOUBLE PRECISION / (%s + branch_rank) AS weight FROM lexical "
            "UNION ALL "
            "SELECT doc_id, %s::DOUBLE PRECISION / (%s + branch_rank) AS weight FROM semantic"
            ") AS fused GROUP BY doc_id ORDER BY score DESC, doc_id LIMIT %s"
        )
        params = (
            *match_params,
            candidates,
            values,
            candidates,
            1.0 - alpha,
            rrf_k,
            alpha,
            rrf_k,
            int(limit),
        )
        with self._connection().cursor() as cur:
            cur.execute(sql, params)
            return [
                {"doc_id": str(row["doc_id"]), "score": float(row["score"])}
                for row in cur.fetchall()
            ]
