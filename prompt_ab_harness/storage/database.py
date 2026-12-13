import sqlite3, json, logging, time
from pathlib import Path
from typing import Optional
from contextlib import contextmanager
from prompt_ab_harness.core.models import Variant, Task, Run, Evaluation, ExperimentConfig, ExperimentStatus, RunStatus

logger = logging.getLogger(__name__)

class Database:
    def __init__(self, db_path="prompt_ab.db"):
        self.db_path = Path(db_path)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn; conn.commit()
        except Exception:
            conn.rollback(); raise
        finally:
            conn.close()

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending', config_json TEXT NOT NULL,
                    created_at REAL NOT NULL, started_at REAL DEFAULT 0,
                    completed_at REAL DEFAULT 0, error TEXT DEFAULT '',
                    judge_cost_usd REAL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS variants (
                    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, name TEXT NOT NULL,
                    template TEXT NOT NULL, system_prompt TEXT DEFAULT '', description TEXT DEFAULT '',
                    model TEXT NOT NULL, temperature REAL DEFAULT 0.7, max_tokens INTEGER DEFAULT 1024,
                    metadata_json TEXT DEFAULT '{}', created_at REAL NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id));
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, input TEXT NOT NULL,
                    expected_output TEXT DEFAULT '', category TEXT DEFAULT 'general',
                    weight REAL DEFAULT 1.0, metadata_json TEXT DEFAULT '{}',
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id));
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, variant_id TEXT NOT NULL,
                    task_id TEXT NOT NULL, repeat_index INTEGER DEFAULT 0,
                    prompt_rendered TEXT NOT NULL, response TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending', input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0, latency_ms REAL DEFAULT 0,
                    error TEXT DEFAULT '', model TEXT DEFAULT '', attempts INTEGER DEFAULT 0,
                    created_at REAL NOT NULL, completed_at REAL DEFAULT 0,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id));
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, experiment_id TEXT NOT NULL,
                    variant_id TEXT NOT NULL, task_id TEXT NOT NULL, score REAL NOT NULL,
                    position_a_score REAL DEFAULT 0, position_b_score REAL DEFAULT 0,
                    bias_corrected INTEGER DEFAULT 0, reasoning TEXT DEFAULT '',
                    criteria_json TEXT DEFAULT '{}', judge_model TEXT NOT NULL,
                    status TEXT DEFAULT 'completed', error TEXT DEFAULT '',
                    created_at REAL NOT NULL, FOREIGN KEY (run_id) REFERENCES runs(id));
                CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
                CREATE INDEX IF NOT EXISTS idx_runs_variant ON runs(variant_id);
                CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS idx_evals_experiment ON evaluations(experiment_id);
                CREATE INDEX IF NOT EXISTS idx_evals_variant ON evaluations(variant_id);
            """)
            self._add_missing_columns(conn, "runs", {
                "attempts": "INTEGER DEFAULT 0",
            })
            self._add_missing_columns(conn, "experiments", {
                "judge_cost_usd": "REAL DEFAULT 0",
            })
            self._add_missing_columns(conn, "evaluations", {
                "status": "TEXT DEFAULT 'completed'",
                "error": "TEXT DEFAULT ''",
            })

    @staticmethod
    def _add_missing_columns(conn, table, columns):
        """Upgrade databases created before a column existed (CREATE TABLE IF NOT EXISTS won't)."""
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    def save_experiment(self, exp_id, config, status=ExperimentStatus.PENDING):
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO experiments (id,name,description,status,config_json,created_at) VALUES(?,?,?,?,?,?)",
                (exp_id, config.name, config.description, status.value, json.dumps(config.to_dict()), time.time()))

    def update_experiment_config(self, exp_id, config):
        with self._conn() as conn:
            conn.execute("UPDATE experiments SET config_json=? WHERE id=?",
                         (json.dumps(config.to_dict()), exp_id))

    def update_experiment_status(self, exp_id, status, error=""):
        with self._conn() as conn:
            now = time.time()
            if status == ExperimentStatus.RUNNING:
                conn.execute("UPDATE experiments SET status=?,started_at=? WHERE id=?", (status.value, now, exp_id))
            elif status in (ExperimentStatus.COMPLETED, ExperimentStatus.FAILED):
                conn.execute("UPDATE experiments SET status=?,completed_at=?,error=? WHERE id=?", (status.value, now, error, exp_id))
            else:  # PENDING, PAUSED: keep the reason (e.g. budget reached)
                conn.execute("UPDATE experiments SET status=?,error=? WHERE id=?", (status.value, error, exp_id))

    def add_judge_cost(self, exp_id, amount_usd):
        """Judge spend is per experiment, not per run; it accumulates across resumed executions."""
        with self._conn() as conn:
            conn.execute("UPDATE experiments SET judge_cost_usd = COALESCE(judge_cost_usd, 0) + ? WHERE id=?",
                         (amount_usd, exp_id))

    def get_experiment(self, exp_id):
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
            return dict(row) if row else None

    def list_experiments(self, limit=20):
        with self._conn() as conn:
            rows = conn.execute("""SELECT e.*,
                (SELECT COUNT(*) FROM variants WHERE experiment_id=e.id) as variant_count,
                (SELECT COUNT(*) FROM tasks WHERE experiment_id=e.id) as task_count,
                (SELECT COUNT(*) FROM runs WHERE experiment_id=e.id) as run_count,
                (SELECT COUNT(*) FROM runs WHERE experiment_id=e.id AND status='completed') as completed_runs
                FROM experiments e ORDER BY created_at DESC LIMIT ?""", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def save_variant(self, variant, experiment_id):
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO variants (id,experiment_id,name,template,system_prompt,description,model,temperature,max_tokens,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (variant.id, experiment_id, variant.name, variant.template,
                 variant.system_prompt or "", variant.description, variant.model,
                 None,  # temperature column kept for old databases; no longer sent to the API
                 variant.max_tokens, json.dumps(variant.metadata), variant.created_at))

    def get_variants(self, experiment_id):
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM variants WHERE experiment_id=? ORDER BY created_at", (experiment_id,)).fetchall()
            return [Variant(id=r["id"],name=r["name"],template=r["template"],system_prompt=r["system_prompt"] or None,
                           description=r["description"],model=r["model"],
                           max_tokens=r["max_tokens"],metadata=json.loads(r["metadata_json"]),created_at=r["created_at"]) for r in rows]

    def save_task(self, task, experiment_id):
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO tasks (id,experiment_id,input,expected_output,category,weight,metadata_json) VALUES(?,?,?,?,?,?,?)",
                (task.id, experiment_id, task.input, task.expected_output or "", task.category, task.weight, json.dumps(task.metadata)))

    def get_tasks(self, experiment_id):
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM tasks WHERE experiment_id=?", (experiment_id,)).fetchall()
            return [Task(id=r["id"],input=r["input"],expected_output=r["expected_output"] or None,
                        category=r["category"],weight=r["weight"],metadata=json.loads(r["metadata_json"])) for r in rows]

    def save_run(self, run):
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO runs (id,experiment_id,variant_id,task_id,repeat_index,prompt_rendered,response,status,input_tokens,output_tokens,latency_ms,error,model,attempts,created_at,completed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run.id, run.experiment_id, run.variant_id, run.task_id, run.repeat_index,
                 run.prompt_rendered, run.response, run.status.value, run.input_tokens,
                 run.output_tokens, run.latency_ms, run.error, run.model, run.attempts,
                 run.created_at, run.completed_at))

    def reset_failed_runs(self, experiment_id, max_attempts):
        """Put failed runs back to pending so the next execution retries them.
        Runs already tried max_attempts times stay failed.
        Returns (reset_count, left_failed_count)."""
        with self._conn() as conn:
            reset = conn.execute("""UPDATE runs SET status='pending', error=''
                WHERE experiment_id=? AND status='failed' AND attempts < ?""",
                (experiment_id, max_attempts)).rowcount
            left = conn.execute("SELECT COUNT(*) FROM runs WHERE experiment_id=? AND status='failed'",
                                (experiment_id,)).fetchone()[0]
            return reset, left

    def get_runs(self, experiment_id, variant_id=None, status=None):
        with self._conn() as conn:
            conditions = ["experiment_id = ?"]; params = [experiment_id]
            if variant_id: conditions.append("variant_id = ?"); params.append(variant_id)
            if status: conditions.append("status = ?"); params.append(status.value)
            rows = conn.execute(f"SELECT * FROM runs WHERE {' AND '.join(conditions)}", params).fetchall()
            return [dict(r) for r in rows]

    def get_pending_runs(self, experiment_id): return self.get_runs(experiment_id, status=RunStatus.PENDING)

    def count_runs(self, experiment_id, status=None):
        with self._conn() as conn:
            if status:
                return conn.execute("SELECT COUNT(*) FROM runs WHERE experiment_id=? AND status=?", (experiment_id, status)).fetchone()[0]
            return conn.execute("SELECT COUNT(*) FROM runs WHERE experiment_id=?", (experiment_id,)).fetchone()[0]

    def save_evaluation(self, ev):
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO evaluations (id,run_id,experiment_id,variant_id,task_id,score,position_a_score,position_b_score,bias_corrected,reasoning,criteria_json,judge_model,status,error,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ev.id, ev.run_id, ev.experiment_id, ev.variant_id, ev.task_id, ev.score,
                 ev.position_a_score, ev.position_b_score, 1 if ev.bias_corrected else 0,
                 ev.reasoning, json.dumps(ev.criteria_scores), ev.judge_model,
                 ev.status.value, ev.error, ev.created_at))

    def delete_evaluations_for_runs(self, run_ids):
        """Remove every evaluation of these runs, before judging them again."""
        run_ids = list(run_ids)
        with self._conn() as conn:
            for i in range(0, len(run_ids), 500):   # stay under SQLite's variable limit
                chunk = run_ids[i:i + 500]
                conn.execute(f"DELETE FROM evaluations WHERE run_id IN ({','.join('?' * len(chunk))})", chunk)

    def get_evaluations(self, experiment_id, variant_id=None, include_failed=False):
        """Evaluations with a real score. Failed ones (judge error) only when include_failed=True."""
        with self._conn() as conn:
            conditions = ["experiment_id = ?"]; params = [experiment_id]
            if variant_id: conditions.append("variant_id = ?"); params.append(variant_id)
            if not include_failed: conditions.append("status = 'completed'")
            rows = conn.execute(f"SELECT * FROM evaluations WHERE {' AND '.join(conditions)}", params).fetchall()
            result = []
            for r in rows:
                d = dict(r); d["criteria_scores"] = json.loads(d.pop("criteria_json","{}"))
                d["debiased_score"] = ((d["position_a_score"]+d["position_b_score"])/2
                    if d["bias_corrected"] and d["position_a_score"] and d["position_b_score"] else d["score"])
                result.append(d)
            return result

    def get_scores_by_variant(self, experiment_id):
        evals = self.get_evaluations(experiment_id)
        result = {}
        for ev in evals:
            vid = ev["variant_id"]
            result.setdefault(vid, []).append(ev["debiased_score"])
        return result

    def get_scores_by_task_and_variant(self, experiment_id):
        evals = self.get_evaluations(experiment_id)
        result = {}
        for ev in evals:
            tid, vid = ev["task_id"], ev["variant_id"]
            result.setdefault(tid, {}).setdefault(vid, []).append(ev["debiased_score"])
        return result

    def get_category_scores(self, experiment_id):
        with self._conn() as conn:
            rows = conn.execute("""SELECT e.variant_id, t.category,
                AVG(CASE WHEN e.bias_corrected AND e.position_a_score AND e.position_b_score
                THEN (e.position_a_score+e.position_b_score)/2.0 ELSE e.score END) as mean_score
                FROM evaluations e JOIN tasks t ON e.task_id=t.id
                WHERE e.experiment_id=? AND e.status='completed'
                GROUP BY e.variant_id, t.category""", (experiment_id,)).fetchall()
            result = {}
            for r in rows:
                result.setdefault(r["variant_id"],{})[r["category"]] = round(r["mean_score"],3)
            return result

    def get_experiment_cost_summary(self, experiment_id):
        with self._conn() as conn:
            # No status filter in WHERE: failed runs must be counted too (they were always 0 before).
            row = conn.execute("""SELECT
                SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) as run_count,
                SUM(CASE WHEN status='completed' THEN input_tokens ELSE 0 END) as total_input,
                SUM(CASE WHEN status='completed' THEN output_tokens ELSE 0 END) as total_output,
                AVG(CASE WHEN status='completed' THEN latency_ms END) as avg_latency,
                SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) as failed_count,
                SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) as pending_count
                FROM runs WHERE experiment_id=?""", (experiment_id,)).fetchone()
            return dict(row) if row else {}

    def count_failed_evaluations(self, experiment_id):
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM evaluations WHERE experiment_id=? AND status='failed'",
                                (experiment_id,)).fetchone()[0]

    def experiment_exists(self, exp_id):
        with self._conn() as conn:
            return conn.execute("SELECT 1 FROM experiments WHERE id=?", (exp_id,)).fetchone() is not None

    def delete_experiment(self, exp_id):
        with self._conn() as conn:
            for table in ["evaluations","runs","tasks","variants"]:
                conn.execute(f"DELETE FROM {table} WHERE experiment_id=?", (exp_id,))
            conn.execute("DELETE FROM experiments WHERE id=?", (exp_id,))
