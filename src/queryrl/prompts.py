"""One prompt for every system. Only the few-shot baseline adds examples."""

SYSTEM = (
    "You write SQLite queries. Given table definitions and a question, "
    "reply with one SQL query that answers the question. Reply with the SQL only."
)


def user_message(context, question):
    return f"Tables:\n{context}\n\nQuestion: {question}"


def messages(context, question, examples=()):
    """Chat messages for one question. `examples` are rows with context, question and sql."""
    chat = [{"role": "system", "content": SYSTEM}]
    for ex in examples:
        chat.append({"role": "user", "content": user_message(ex["context"], ex["question"])})
        chat.append({"role": "assistant", "content": ex["sql"]})
    chat.append({"role": "user", "content": user_message(context, question)})
    return chat
