"""Загрузка исходных данных и формирование ответа средствами SQLite."""
from __future__ import annotations

import logging
from contextlib import closing

from langchain_core.runnables import RunnableConfig

from ..analyst_agent.contract.messages import final_message, last_user_text
from ..analyst_agent.db.core import build_run_db
from ..analyst_agent.nodes.load import make_load_data_node as make_dataset_loader
from ..analyst_agent.nodes.load import metrics_obj
from ..analyst_agent.state import AnalystState

logger = logging.getLogger(__name__)

# Текст ответа целиком формируется SQL: ровно одна строка и одна колонка.
# Для другого отчёта достаточно заменить этот запрос. Вопрос в SQL не попадает.
ANSWER_SQL = """
SELECT COALESCE(
    'Список сотрудников:' || char(10) || char(10) || group_concat(line, char(10)),
    'В загруженных данных нет сотрудников.'
) AS answer
FROM (
    SELECT '- ' || COALESCE(NULLIF(trim(fio), ''), 'Сотрудник ' || person_key)
        || CASE WHEN tabnum IS NOT NULL
             THEN ' (таб. № ' || tabnum || ')' ELSE '' END
        || CASE WHEN NULLIF(trim(post), '') IS NOT NULL
             THEN ' — ' || trim(post) ELSE '' END AS line
    FROM person
    WHERE is_me = 0
    ORDER BY ru_lower(COALESCE(NULLIF(trim(fio), ''), person_key)), person_key
)
"""


def make_load_data_node():
    """Переиспользуем загрузчик без подготовки знаний, инсайтов и памяти."""
    load_dataset = make_dataset_loader()

    async def load_data(state: AnalystState, config: RunnableConfig) -> dict:
        update = await load_dataset(state, config)
        update["dashboard_mode"] = False
        update["turn_no"] = state.get("turn_no", 0)
        return update

    return load_data


def make_sql_answer_node():
    def sql_answer(state: AnalystState, config: RunnableConfig) -> dict:
        error = state.get("metrics_error")
        cached_answer = state.get("metrics_summary")
        reused = not error and cached_answer is not None
        answer = "Не удалось загрузить данные сотрудников. Повторите запрос позже."
        if reused:
            # Первый успешный SQL-ответ закреплён за диалогом в чекпойнтере.
            answer = cached_answer
        elif not error:
            try:
                dataset = metrics_obj(state.get("metrics"))
                if dataset is None:
                    raise ValueError("Датасет должен быть JSON-объектом.")
                # Соединение принадлежит только этому вызову и всегда закрывается.
                # Сборка SQLite и расчёт аналитики локальны, без внешних сервисов.
                with closing(build_run_db(dataset, state.get("aggregates")).conn) as conn:
                    rows = conn.execute(ANSWER_SQL).fetchall()
                    if len(rows) != 1 or len(rows[0]) != 1 or not isinstance(rows[0][0], str):
                        raise ValueError("SQL должен вернуть одну текстовую ячейку.")
                    answer = rows[0][0]
            except Exception as exc:  # noqa: BLE001 — ошибка данных или SQL
                logger.exception("sql_answer: не удалось сформировать ответ")
                error = f"{type(exc).__name__}: {exc}"[:300]
                answer = "Не удалось сформировать ответ по загруженным данным."

        update = {
            "messages": [final_message(answer, config)],
            "analytics_question": last_user_text(state),
            "analytics_answer": answer,
            "analytics_error": error,
            "turn_no": state.get("turn_no", 0) + 1,
            "reasoning_trace": [{
                "stage": "sql_answer",
                "kind": "error" if error else "cache" if reused else "sql",
                "summary": (
                    "Ответ не сформирован." if error else
                    "Возвращён сохранённый SQL-ответ." if reused else
                    "Ответ сформирован SQL-запросом."
                ),
            }],
        }
        if not error and cached_answer is None:
            update["metrics_summary"] = answer
        return update

    return sql_answer
