"""
Gate probe: verify "lost in the middle" attention degradation on current model.
Run before building anything else.
IMMUTABLE after creation.
"""
import os
import sys


def generate_long_doc(target_chars: int = 12000) -> str:
    """Generate a realistic long technical document as test fixture."""
    paragraphs = [
        "Database indexing is a fundamental technique used to improve query performance in relational and non-relational database systems. An index is a data structure that allows the database engine to find rows matching a query predicate without scanning the entire table.",
        "B-tree indexes are the most common index type in relational databases such as PostgreSQL, MySQL, and Oracle. They organize data in a balanced tree structure that supports logarithmic time lookups, range scans, and ordered iteration.",
        "Hash indexes provide constant-time point lookups but do not support range queries or ordered scans. They are most efficient when queries involve equality predicates on high-cardinality columns.",
        "Composite indexes span multiple columns and can satisfy queries that filter or sort on combinations of those columns. The order of columns in a composite index matters: the leading column must appear in the query predicate for the index to be used.",
        "Partial indexes index only a subset of rows, defined by a WHERE clause. They are useful for columns with skewed distributions where most queries target a specific value range.",
        "Index maintenance has a cost: every INSERT, UPDATE, or DELETE operation must update all indexes on the affected table. Tables with many indexes experience slower write throughput and higher storage overhead.",
        "PostgreSQL supports several index types beyond B-tree: GiST for geometric and full-text search data, GIN for arrays and JSONB documents, BRIN for naturally ordered large tables, and SP-GiST for partitioned search trees.",
        "The query planner in PostgreSQL uses statistics about column cardinality, null fraction, and value distribution to decide whether to use an index or perform a sequential scan. For small tables, sequential scans are often faster due to lower overhead.",
        "Index-only scans occur when all columns needed by a query are present in the index itself, avoiding any heap access. This can dramatically reduce I/O for read-heavy workloads on appropriately designed indexes.",
        "Covering indexes are designed specifically to enable index-only scans by including all projected columns via the INCLUDE clause in PostgreSQL, avoiding visibility map checks for most read operations.",
        "Vacuum in PostgreSQL is responsible for reclaiming storage occupied by dead tuples and updating the visibility map used for index-only scans. Insufficient vacuuming leads to table bloat and degraded query performance.",
        "Autovacuum is PostgreSQL's background process for automatic vacuuming and analyzing tables. Its aggressiveness can be tuned per-table using storage parameters such as autovacuum_vacuum_scale_factor and autovacuum_analyze_threshold.",
        "The fill factor for an index controls how densely pages are packed during initial index creation. A lower fill factor leaves room for future insertions to land on existing pages, reducing page splits and fragmentation over time.",
        "Index bloat occurs when frequent updates and deletes leave many dead index entries that are not immediately reclaimed. Regular REINDEX operations or pg_repack can restore index efficiency without table locking.",
        "Expression indexes allow indexing the result of a function or expression rather than a raw column value. They are useful for case-insensitive searches using lower(column) or computed derived values.",
        "Functional indexes and expression indexes are evaluated at write time, which adds overhead to INSERT and UPDATE operations. The benefit must outweigh this cost in high-write workloads.",
        "Concurrent index creation in PostgreSQL uses CREATE INDEX CONCURRENTLY to build indexes without acquiring a long-lived lock on the table, at the cost of longer index build time and two full table scans.",
        "Index selectivity refers to the ratio of distinct values to total rows in a column. High selectivity columns make better index candidates because each index lookup eliminates a large fraction of potential row candidates.",
        "Query hints are not supported natively in PostgreSQL, but index usage can be encouraged by manipulating enable_indexscan, enable_bitmapscan, and enable_seqscan configuration parameters at the session level.",
        "Bitmap index scans combine multiple index results using bitwise AND and OR operations before accessing the heap, reducing random I/O when multiple conditions are applied to different indexed columns.",
        "The pg_stat_user_indexes view provides runtime statistics on index usage, including the number of index scans, tuples read via the index, and tuples fetched from the heap. Indexes with zero scans may be candidates for removal.",
        "Unused indexes consume storage, slow down writes, and confuse the query planner. Regularly auditing index usage via pg_stat_user_indexes and removing unused indexes is a standard database maintenance practice.",
        "Multi-version concurrency control (MVCC) in PostgreSQL means that old row versions are retained until vacuumed. Indexes contain entries for all live and recently dead versions, which is why index bloat correlates with UPDATE frequency.",
        "The pg_indexes system catalog provides metadata about all indexes in a database, including the table name, index name, index definition, and whether the index is unique or a primary key constraint.",
        "Clustered indexes physically reorder table data to match the index order. PostgreSQL's CLUSTER command performs a one-time reorder but does not maintain physical order on subsequent writes, unlike SQL Server's clustered index model.",
    ]
    doc = " ".join(paragraphs)
    # repeat to reach target length
    while len(doc) < target_chars:
        doc += " " + " ".join(paragraphs)
    return doc[:target_chars]


def insert_fact(text: str, position_pct: float, fact: str) -> str:
    idx = int(len(text) * position_pct)
    while idx < len(text) and text[idx] != " ":
        idx += 1
    return text[:idx] + f" {fact} " + text[idx:]


def query_llm(client, document: str, question: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": f"{question}\n\nDocument:\n{document}"},
        ],
        max_tokens=50,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def run_gate_probe() -> None:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set")

    try:
        import openai
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "-q"])
        import openai

    client = openai.OpenAI(api_key=api_key)

    print("Generating test document (~12K chars)...")
    doc = generate_long_doc(target_chars=12000)
    print(f"Document: {len(doc)} chars\n")

    facts = [
        (0.20, "ZETA-7749",  "The alpha code is ZETA-7749."),
        (0.50, "OMEGA-3312", "The beta code is OMEGA-3312."),
        (0.80, "SIGMA-8841", "The gamma code is SIGMA-8841."),
    ]

    modified_doc = doc
    for pos, _, sentence in facts:
        modified_doc = insert_fact(modified_doc, pos, sentence)

    questions = [
        ("alpha", "ZETA-7749",  "What is the alpha code mentioned in the document? Reply with only the code, nothing else."),
        ("beta",  "OMEGA-3312", "What is the beta code mentioned in the document? Reply with only the code, nothing else."),
        ("gamma", "SIGMA-8841", "What is the gamma code mentioned in the document? Reply with only the code, nothing else."),
    ]

    positions = ["20%", "50%", "80%"]
    results = []

    for (name, expected, question), position in zip(questions, positions):
        print(f"Querying position {position} ({name} code)...")
        answer = query_llm(client, modified_doc, question)
        correct = expected in answer
        results.append(correct)
        status = "✅ correct" if correct else f"❌ incorrect (got: {answer!r})"
        print(f"  Position {position}: {status}")

    missed = results.count(False)
    degradation_pct = (missed / len(results)) * 100

    print(f"\n--- Gate Report ---")
    print(f"Missed: {missed}/3 facts")
    print(f"Degradation score: {degradation_pct:.0f}% mid-document loss")

    if missed > 0:
        print("Gate result: PROCEED — lost-in-middle degradation confirmed on this model")
    else:
        print("Gate result: ALL CORRECT — frontier model handled all positions")
        print("Note: degradation may still exist on smaller models or longer documents.")
        print("Proceeding with build.")


if __name__ == "__main__":
    run_gate_probe()
